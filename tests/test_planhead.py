import dataclasses
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest
import torch

from cosmos_latents.planhead import (
    COLUMNS,
    LOCAL_COLUMNS,
    PlanHead,
    Readout,
    action_consistency,
    batch_tensors,
    chunk_actions,
    clip_from_latent,
    clip_from_tokens,
    distance_alignment,
    euler_to_rotm,
    evaluate_readout,
    fit_head,
    fit_linear,
    fold_actions,
    head_states,
    integrate_actions,
    latent_positions,
    local_rows,
    local_table,
    loco_linear,
    loo_linear,
    recover_total_action,
    step_actions,
    table,
    world_actions,
)

SCRIPTS = pathlib.Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
from plan_head import load_folder, split  # noqa: E402

# the scripts, run as programs, need the package on the path as the tests have it
ENV = {
    **os.environ,
    "PYTHONPATH": os.pathsep.join(filter(None, [str(SCRIPTS.parent / "src"), os.environ.get("PYTHONPATH")])),
}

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


def _euler2rotm(e):
    """NVIDIA's dataset_utils.euler2rotm: R = Rz(gamma) Ry(beta) Rx(alpha)."""
    a, b, c = e
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return rz @ ry @ rx


def _rotm2euler(R):
    """NVIDIA's dataset_utils.rotm2euler (the non-singular branch, angles in (-pi, pi])."""
    sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    assert sy >= 1e-6
    return np.array([np.arctan2(R[2, 1], R[2, 2]), np.arctan2(-R[2, 0], sy), np.arctan2(R[1, 0], R[0, 0])])


def _nvidia_actions(states, gripper, scale=20.0):
    """NVIDIA's dataset_local._get_actions without accumulation: the translation and the rotation from one frame to
    the next in the previous frame's gripper frame, then the gripper state of the later frame, scaled."""
    out = np.zeros((len(states) - 1, 7))
    for k in range(1, len(states)):
        prev, curr = _euler2rotm(states[k - 1, 3:6]), _euler2rotm(states[k, 3:6])
        out[k - 1, :3] = prev.T @ (states[k, :3] - states[k - 1, :3])
        out[k - 1, 3:6] = _rotm2euler(prev.T @ curr)
        out[k - 1, 6] = gripper[k]
    out[:, :6] *= scale
    return out


def test_euler_to_rotm_matches_nvidia():
    rng = np.random.default_rng(3)
    for _ in range(5):
        e = rng.uniform(-1.5, 1.5, size=3)
        np.testing.assert_allclose(euler_to_rotm(torch.from_numpy(e)).numpy(), _euler2rotm(e), atol=1e-12)
    batch = euler_to_rotm(torch.from_numpy(rng.uniform(-1, 1, size=(2, 4, 3))))
    assert batch.shape == (2, 4, 3, 3)


def test_integrated_actions_keep_the_recorded_distances():
    """Positions integrated from NVIDIA's actions are the recorded positions up to one rotation and shift, so every
    distance between two frames is the recorded one, with the arm rotating as it moves."""
    rng = np.random.default_rng(4)
    clips = []
    for _ in range(3):
        pos = np.cumsum(rng.normal(size=(13, 3)) * 0.02, axis=0)
        rpy = np.cumsum(rng.normal(size=(13, 3)) * 0.1, axis=0) + rng.uniform(-1, 1, size=3)
        clips.append(np.concatenate([pos, rpy], axis=1))
    states = np.stack(clips)
    actions = np.stack([_nvidia_actions(s, np.full(13, 0.5)) for s in states])
    p = integrate_actions(torch.from_numpy(actions).float())
    assert p.shape == (3, 13, 3) and p.dtype == torch.float32
    for i in range(3):
        d_true = np.linalg.norm(states[i, :, None, :3] - states[i, None, :, :3], axis=-1)
        d_int = np.linalg.norm(p[i, :, None].numpy() - p[i, None, :].numpy(), axis=-1)
        np.testing.assert_allclose(d_int, d_true, atol=1e-5)
    # the start is the origin; a pure translation without rotation comes back unrotated
    np.testing.assert_array_equal(p[:, 0].numpy(), 0)
    flat = np.concatenate([np.cumsum(rng.normal(size=(5, 3)), axis=0), np.zeros((5, 3))], axis=1)
    a = _nvidia_actions(flat, np.zeros(5))
    q = integrate_actions(torch.from_numpy(a[None]).float())[0].numpy()
    np.testing.assert_allclose(q, flat[:, :3] - flat[0, :3], atol=1e-5)
    # latent frames 0, 4, 8, 12 of the 13 positions; a frame past the end repeats the last one
    lp = latent_positions(p, 4)
    assert lp.shape == (3, 4, 3)
    np.testing.assert_array_equal(lp.numpy(), p[:, [0, 4, 8, 12]].numpy())
    np.testing.assert_array_equal(latent_positions(p[:, :10], 4).numpy(), p[:, [0, 4, 8, 9]].numpy())


def test_head_without_action_matrix():
    head = PlanHead(64, (4, 5), dim=16, action_dim=0)
    assert head.V is None and sum(p.numel() for p in head.parameters()) > 0
    assert head(torch.randn(2, 3, 20, 64)).shape == (2, 3, 16)
    with pytest.raises(AssertionError):
        _ = head.W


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


def test_step_actions_sum_the_chunk():
    chunks = np.arange(2 * 28, dtype=np.float32).reshape(2, 28)
    a = step_actions(chunks)
    assert a.shape == (2, 7)
    np.testing.assert_array_equal(a[0], chunks[0].reshape(4, 7).sum(0))


def test_per_clip_fit_finds_scene_dependent_linear_dynamics():
    """Every clip moves its readout by its own rotation of the world actions: linear within a clip, not across."""
    rng = np.random.default_rng(6)
    states, actions = [], []
    for _ in range(12):
        state, grip = motion(rng)
        a = chunk_actions(world_actions(state, grip), 13)
        q, _ = np.linalg.qr(rng.normal(size=(8, 8)))  # this clip's own map from the 7 summed actions
        s = np.concatenate([np.zeros((1, 8)), (step_actions(a) @ q[:7]).cumsum(0)])
        states.append(s)
        actions.append(a)
    per_clip = [loo_linear(s, step_actions(a)) for s, a in zip(states, actions)]
    assert np.median([r for r, _ in per_clip]) > 0.95
    assert np.mean([k for _, k in per_clip]) > 0.97
    across = loco_linear(states, [step_actions(a) for a in actions])
    assert np.median([r for r, _ in across]) < 0.3
    # a readout with no action structure fails both ways
    noise = [rng.normal(size=s.shape) for s in states]
    assert np.median([loo_linear(s, step_actions(a))[0] for s, a in zip(noise, actions)]) < 0.2


def test_local_rows_and_table():
    rng = np.random.default_rng(7)
    mixing = rng.normal(size=(9, D))
    clips = []
    for i in range(6):
        state, grip = motion(rng)
        clips.append(
            clip_from_latent(f"c{i}", latent_of(state, mixing, rng), (C, 0, H, W), state, world_actions(state, grip))
        )
    readout = Readout("end effector", lambda c: c.pos, fit_linear([c.pos for c in clips], [c.actions for c in clips]))
    rows = local_rows("held-out real", readout, clips, min_steps=8)
    assert [r["fit"] for r in rows] == ["per clip, leave one step out", "global, leave one clip out"]
    assert rows[0]["clips"] == 6 and rows[0]["steps per clip"] == 12.0
    assert rows[0]["median R2"] > 0.99 and rows[1]["median R2"] > 0.99  # the position is linear in world actions
    assert local_rows("x", readout, clips, min_steps=20) == []
    text = local_table(rows)
    assert text.splitlines()[0].count("|") == len(LOCAL_COLUMNS) + 1
    assert "| 100% |" in text.splitlines()[2]


def test_local_script_on_a_trained_head(tmp_path):
    rng = np.random.default_rng(8)
    mixing = rng.normal(size=(9, D))
    write_clips(tmp_path / "real", 60, rng, mixing)
    write_clips(tmp_path / "ckpt", 6, rng, mixing, kind="denoiser")
    out = tmp_path / "out"
    subprocess.run(
        [
            sys.executable,
            SCRIPTS / "plan_head.py",
            "--train",
            str(tmp_path / "real"),
            "--eval",
            f"ck={tmp_path / 'ckpt'}",
            "--out",
            str(out),
            "--actions",
            "world",
            "--dim",
            "32",
            "--width",
            "16",
            "--epochs",
            "3",
            "--device",
            "cpu",
        ],
        check=True,
        capture_output=True,
        env=ENV,
    )
    assert (out / "head.pt").exists()
    result = subprocess.run(
        [sys.executable, SCRIPTS / "plan_head_local.py", "--head", str(out), "--sets", "held-out real", "train"],
        check=True,
        capture_output=True,
        text=True,
        env=ENV,
    )
    text = (out / "local.md").read_text()
    # the 6 evaluation clips share their names with 6 training clips, which are left out: 54 remain, 5 held out
    assert "| held-out real | end effector | per clip, leave one step out | 5 |" in text
    assert "| train | head | global, leave one clip out | 49 |" in text
    assert text.count("\n| ") == 13  # the header line and 2 sets x 3 readouts x 2 fits
    assert "local.md" in result.stdout


def test_latent_pose_unwraps_and_carries_the_gripper():
    from cosmos_latents.planhead import latent_pose

    state = np.zeros((9, 6))
    state[:, 5] = np.linspace(3.0, 3.6, 9)
    state[state[:, 5] > np.pi, 5] -= 2 * np.pi  # yaw passes pi and wraps to -pi in the recording
    grip = np.linspace(0, 1, 9)
    pose = latent_pose(state, grip, 3)
    assert pose.shape == (3, 7)
    np.testing.assert_allclose(pose[:, 5], [3.0, 3.3, 3.6], atol=1e-9)  # unwrapped: no jump of 2 pi
    np.testing.assert_allclose(pose[:, 6], [0.0, 0.5, 1.0])
    assert latent_pose(state[:, :3], grip, 3) is None and latent_pose(state, None, 3) is None


def test_pose_target_counts_every_axis_alike():
    """Clips whose latent shows x, y (large motions, metres) and z (small) alike: a head trained on the metric
    distance follows z less than a head trained on the pose with every axis at its own spread."""
    from cosmos_latents.planhead import batch_tensors, clip_from_latent, fit_head, pose_scale, pose_targets

    rng = np.random.default_rng(7)
    mixing = rng.normal(size=(9, D)) * 0.3
    spread = np.array([0.1, 0.1, 0.01])

    def clip(i):
        steps = rng.normal(size=(49, 3)) * spread / 4
        pos = np.cumsum(steps, axis=0)
        state = np.concatenate([pos, np.zeros((49, 3))], axis=1)
        p = pos[[0] + [4 * k for k in range(1, 13)]] / spread  # what the image shows, every axis at its spread
        feat = np.concatenate([p, np.sin(p), p**2 / 4], axis=1)
        z = feat @ mixing + 0.02 * rng.normal(size=(13, D))
        grip = np.full(49, 0.5)
        return clip_from_latent(f"c{i}", z, (C, 13, H, W), state, world_actions(state, grip), gripper=grip)

    clips = [clip(i) for i in range(120)]
    train, val = clips[:100], clips[100:]
    scale = pose_scale(train)
    np.testing.assert_allclose(scale[:3] / scale[0], spread / spread[0], rtol=0.3)
    with pytest.raises(ValueError):
        pose_targets([dataclasses.replace(train[0], pose=None)], scale)
    t_train, t_val = pose_targets(train, scale), pose_targets(val, scale)
    assert batch_tensors(t_train[:2], "cpu")[2].shape[-1] == 7 and batch_tensors(train[:2], "cpu")[2].shape[-1] == 3

    def z_agreement(trained):
        torch.manual_seed(0)
        head = PlanHead(train[0].tokens.shape[-1], train[0].grid, dim=32, width=16)
        fit_head(head, trained[0], trained[1], epochs=30, batch_size=20, lr=3e-3, lambda_dist=1.0, log=lambda *_: None)
        r = []
        for c in val:
            s = head_states(head, c, "cpu")
            i, j = np.triu_indices(c.frames, 1)
            ds = np.linalg.norm(s[i] - s[j], axis=1)
            dz = np.abs(c.pos[i, 2] - c.pos[j, 2])
            r.append(np.corrcoef(ds, dz)[0, 1])
        return float(np.mean(r))

    a, b = z_agreement((t_train, t_val)), z_agreement((train, val))
    assert a > b + 0.05  # 0.34 against 0.24 with this seed
