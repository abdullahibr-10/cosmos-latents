import os
import sys

import numpy as np
import pytest
import torch

from cosmos_latents.planhead import (
    COLUMNS,
    PlanHead,
    Readout,
    action_consistency,
    batch_tensors,
    chunk_actions,
    clip_from_latent,
    clip_from_tokens,
    distance_alignment,
    evaluate_readout,
    fit_head,
    fit_linear,
    fold_actions,
    head_states,
    recover_total_action,
    table,
    world_actions,
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from plan_head import load_folder, split  # noqa: E402

C, H, W = 16, 8, 10  # latent shape: token grid 4 x 5
D = C * H * W


def motion(rng, n_pix=49):
    """A pose path [n_pix, 6] (a smooth random walk in x, y, z, no rotation) and a gripper state [n_pix]."""
    v = rng.normal(size=3) * 0.02
    pos = [np.zeros(3)]
    for _ in range(n_pix - 1):
        v = 0.9 * v + rng.normal(size=3) * 0.004
        pos.append(pos[-1] + v)
    state = np.concatenate([np.array(pos), np.zeros((n_pix, 3))], axis=1)
    return state, np.full(n_pix, 0.5)


def latent_of(pose, mixing, rng, noise=0.05):
    """Latent frames [T, D] as a fixed nonlinear function of the pose at latent frames 0, 4, 8, ..."""
    p = pose[[0] + [4 * k for k in range(1, 1 + (len(pose) - 1) // 4)], :3]
    feat = np.concatenate([p, np.sin(3 * p), p**2 * 10], axis=1)
    return feat @ mixing + noise * rng.normal(size=(len(p), D))


def write_clips(folder, n, rng, mixing, kind="exp1", shrink=1.0):
    """exp1_encoder.py outputs (z_clip) or exp_denoiser.py outputs (z_real, z_gen with the motion scaled by
    `shrink`, 13 pixel frames)."""
    os.makedirs(folder, exist_ok=True)
    for i in range(n):
        state, grip = motion(rng, 49 if kind == "exp1" else 13)
        z = latent_of(state, mixing, rng)
        if kind == "exp1":
            np.savez(
                os.path.join(folder, f"clip{i}.npz"),
                z_clip=z.astype(np.float32),
                state=state,
                gripper=grip,
                latent_shape=np.array([C, len(z), H, W]),
            )
        else:
            gen = latent_of(state * shrink, mixing, rng).astype(np.float16)
            np.savez(
                os.path.join(folder, f"clip{i}.npz"),
                z_real=z.astype(np.float16),
                z_gen=gen,
                state=state,
                gripper=grip,
                latent_shape=np.array([C, len(z), H, W]),
                n_cond=np.array(1),
            )


def test_chunk_and_fold_actions():
    a = np.arange(12 * 7, dtype=np.float32).reshape(12, 7)
    chunks = chunk_actions(a, 4)
    assert chunks.shape == (3, 28)
    np.testing.assert_array_equal(chunks[1, :7], a[4])
    np.testing.assert_array_equal(fold_actions(chunks), a.sum(0))
    short = chunk_actions(a[:5], 4)  # the model is given zeros for missing actions
    np.testing.assert_array_equal(short[1, 7:], 0)
    np.testing.assert_array_equal(short[1, :7], a[4])


def test_world_actions_are_scaled_differences_with_wrapped_rotation():
    state = np.array([[0, 0, 0, 0, 0, 3.1], [0.1, 0, 0, 0, 0, -3.1]])
    a = world_actions(state, np.array([0.0, 1.0]))
    assert a.shape == (1, 7)
    assert a[0, 0] == pytest.approx(2.0)
    assert a[0, 5] == pytest.approx(20 * (2 * np.pi - 6.2), abs=1e-4)
    assert a[0, 6] == 1.0


def test_distance_alignment_and_action_consistency_on_exact_states():
    rng = np.random.default_rng(0)
    pos = torch.from_numpy(rng.normal(size=(2, 6, 3))).float()
    valid = torch.ones(2, 6, dtype=torch.bool)
    valid[1, 4:] = False
    s = torch.cat([pos * 3, torch.zeros(2, 6, 5)], dim=-1)  # the position itself, scaled
    assert float(distance_alignment(s, pos, valid)) == pytest.approx(0.0, abs=1e-6)
    assert float(distance_alignment(torch.randn(2, 6, 8), pos, valid)) > 0.1
    Wm = torch.from_numpy(rng.normal(size=(8, 28))).float()
    actions = torch.from_numpy(rng.normal(size=(2, 5, 28))).float()
    steps = actions @ Wm.T
    s2 = torch.cat([torch.zeros(2, 1, 8), steps.cumsum(1)], dim=1)
    assert float(action_consistency(s2, actions, Wm, valid)) == pytest.approx(0.0, abs=1e-8)
    s2[1, 5] += 100  # an invalid frame does not count
    assert float(action_consistency(s2, actions, Wm, valid)) == pytest.approx(0.0, abs=1e-8)


def test_head_shapes_and_unit_columns():
    head = PlanHead(64, (4, 5), dim=16)
    s = head(torch.randn(2, 3, 20, 64))
    assert s.shape == (2, 3, 16)
    np.testing.assert_allclose(head.W.norm(dim=0).detach().numpy(), 1.0, atol=1e-6)
    with pytest.raises(ValueError):
        head(torch.randn(1, 2, 21, 64))


def test_batch_padding():
    rng = np.random.default_rng(1)
    mixing = rng.normal(size=(9, D))
    clips = []
    for n_pix in (49, 13):
        state, grip = motion(rng, n_pix)
        clips.append(
            clip_from_latent(
                f"c{n_pix}", latent_of(state, mixing, rng), (C, 0, H, W), state, world_actions(state, grip)
            )
        )
    tokens, actions, pos, valid = batch_tensors(clips, "cpu")
    assert tokens.shape == (2, 13, 20, 64) and actions.shape == (2, 12, 28) and pos.shape == (2, 13, 3)
    assert valid[1].sum() == 4 and valid[0].all()
    assert float(tokens[1, 4:].abs().sum()) == 0.0


def test_recovery_of_the_total_translation_through_a_linear_readout():
    rng = np.random.default_rng(2)
    clips = []
    for i in range(30):
        state, grip = motion(rng)
        clips.append(
            clip_from_latent(
                f"c{i}", latent_of(state, np.eye(9, D), rng, noise=0.0), (C, 0, H, W), state, world_actions(state, grip)
            )
        )
    # the position is exactly linear in world actions (each of the 4 slots of a chunk moves it by 1/20 of the action)
    Wp = fit_linear([c.pos for c in clips], [c.actions for c in clips])
    np.testing.assert_allclose(Wp[:, :3] + Wp[:, 7:10] + Wp[:, 14:17] + Wp[:, 21:24], np.eye(3) / 5, atol=2e-3)
    readout = Readout("end effector", lambda c: c.pos, Wp)
    row = evaluate_readout(readout, clips)
    assert row["rho"] == pytest.approx(1.0)
    assert row["action R2"] > 0.99
    assert row["translation error"] < 0.03 and row["translation cosine"] > 0.999
    total = recover_total_action(clips[0].pos, Wp)
    np.testing.assert_allclose(total[:3], fold_actions(clips[0].actions)[:3], rtol=0.03)


def test_token_clips_take_the_token_mean_as_raw():
    rng = np.random.default_rng(3)
    state, grip = motion(rng, 13)
    tokens = rng.normal(size=(4, 20, 32)).astype(np.float32)
    clip = clip_from_tokens("t", tokens, (4, 5), state, world_actions(state, grip))
    assert clip.tokens.shape == (4, 20, 32) and clip.raw.shape == (4, 32) and clip.actions.shape == (3, 28)
    np.testing.assert_allclose(clip.raw, tokens.mean(1), atol=1e-6)


def test_head_learns_a_planning_readout(tmp_path):
    torch.manual_seed(0)
    rng = np.random.default_rng(4)
    mixing = rng.normal(size=(9, D))
    write_clips(tmp_path / "real", 80, rng, mixing)
    write_clips(tmp_path / "ckpt", 12, rng, mixing, kind="denoiser", shrink=0.5)
    pool = load_folder(str(tmp_path / "real"), "world")
    assert len(pool) == 80 and pool[0].frames == 13 and pool[0].grid == (4, 5)
    train, val = split(pool, 0.2, 0)
    assert len(train) == 64 and len(val) == 16
    head = PlanHead(64, (4, 5), dim=32, width=16)  # dim >= 28, so that W has full column rank and a planner's
    # least-squares actions are unique
    logs = fit_head(head, train, val, epochs=60, batch_size=16, lr=3e-3, lambda_dist=1.0, log=lambda *_: None)
    assert logs[-1].val_act < 0.3 * logs[0].val_act

    W_head = head.W.detach().numpy().astype(np.float64)
    assert np.linalg.matrix_rank(W_head) == 28
    readout = Readout("head", lambda c: head_states(head, c), W_head)
    held = evaluate_readout(readout, val)
    assert held["rho"] > 0.95
    assert held["action R2"] > 0.5
    assert held["translation error"] < 0.15
    assert held["translation cosine"] > 0.95

    real = load_folder(str(tmp_path / "ckpt"), "world")
    gen = load_folder(str(tmp_path / "ckpt"), "world", generated=True)
    assert len(real) == len(gen) == 12 and gen[0].frames == 4
    on_real = evaluate_readout(readout, real)
    on_gen = evaluate_readout(readout, gen)
    # the generated clips move half as far as the actions say, and the readout sees it
    assert 0.35 < on_gen["translation error"] < 0.65 and on_real["translation error"] < 0.15
    assert on_gen["translation cosine"] > 0.95

    rows = [{"set": "held-out real", "readout": "head", **held}]
    text = table(rows)
    assert text.splitlines()[0].count("|") == len(COLUMNS) + 1
    assert text.splitlines()[2].startswith("| held-out real | head | 16 | 13.0 |")


def test_denoiser_folder_without_generated_clips(tmp_path):
    rng = np.random.default_rng(5)
    write_clips(tmp_path / "real", 2, rng, rng.normal(size=(9, D)))
    with pytest.raises(ValueError):
        load_folder(str(tmp_path / "real"), "world", generated=True)
    with pytest.raises(FileNotFoundError):
        load_folder(str(tmp_path / "none"), "world")
