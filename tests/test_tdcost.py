import numpy as np
import torch

from cosmos_latents.tdcost import TDHead, evaluate_td, fit_td, load_head, pool_tokens, save_head, td_loss


def test_pool_tokens():
    f = torch.arange(2 * 3 * 16 * 20 * 4, dtype=torch.float32).view(2, 3, 320, 4)
    p = pool_tokens(f)
    assert p.shape == (2, 3, 80, 4)
    grid = f.view(2, 3, 16, 20, 4)
    np.testing.assert_allclose(p[0, 0, 0].numpy(), grid[0, 0, :2, :2].reshape(4, 4).mean(0).numpy())


def test_distance_is_directed_and_zero_on_itself():
    torch.manual_seed(0)
    head = TDHead(8, (4, 5), dim=16, width=8, n_asym=4)
    s = torch.randn(3, 16)
    assert torch.allclose(head.distance(s, s), torch.zeros(3))
    a, b = s[0], s[1]
    assert not torch.isclose(head.distance(a, b), head.distance(b, a))


def _clips(rng, n, mix):
    """Clips whose frames show a hand moving along a line from a clip-specific start: the state features of frames
    0..3 and the goal features of latent frames 1..3 (the goal view adds a small shift, as the planner's goal clip
    differs from the real one)."""
    states, goals = [], []
    for _ in range(n):
        start, step = rng.normal(size=2), rng.normal(size=2) * 0.5
        pos = start + np.arange(4)[:, None] * step  # [4, 2]
        feat = np.tanh(pos @ mix)  # [4, 20 * 8]
        states.append(feat.reshape(4, 20, 8))
        goals.append((np.tanh(pos[1:] @ mix) + 0.02).reshape(3, 20, 8))
    return np.stack(states).astype(np.float16), np.stack(goals).astype(np.float16)


def test_head_learns_steps_to_goal(tmp_path):
    rng = np.random.default_rng(1)
    torch.manual_seed(0)
    mix = rng.normal(size=(2, 160))
    train, val = _clips(rng, 300, mix), _clips(rng, 60, mix)
    gi = np.array([1, 2, 3])
    head = TDHead(8, (4, 5), dim=32, width=16, n_asym=8)
    before = evaluate_td(head, *val, gi, margin=4.0)
    logs = fit_td(head, train, val, gi, margin=4.0, epochs=40, batch_size=32, lr=3e-3, log=lambda *_: None)
    after = evaluate_td(head, *val, gi, margin=4.0)
    assert logs[-1].val_temporal < logs[0].val_temporal
    assert after["rho steps"] > 0.85 and after["rho steps"] > before["rho steps"]
    assert after["error steps"] < 0.8 and after["cross apart"] > 0.6
    loss, t, h = td_loss(
        head, torch.tensor(val[0][:4]).float(), torch.tensor(val[1][:4]).float(), torch.tensor(gi), 4.0
    )
    assert torch.isfinite(loss) and float(t) >= 0 and float(h) >= 0
    save_head(head, str(tmp_path / "h.pt"), {"margin": 4.0})
    again = load_head(str(tmp_path / "h.pt"))
    s = torch.tensor(val[0][:2]).float()
    assert torch.allclose(again(s), head(s))


def test_goal_video_holds_the_goal_frame():
    import os
    import sys

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    from td_features import goal_video_frames

    frames = np.arange(13)[:, None, None, None] * np.ones((13, 2, 2, 3), np.uint8)
    v = goal_video_frames(frames, 2, 13)
    assert v.shape == (13, 2, 2, 3) and v[0, 0, 0, 0] == 0 and np.all(v[1:, 0, 0, 0] == 8)


def test_td_head_trains_on_fewer_clips_with_the_same_held_out_clips(tmp_path, monkeypatch):
    import json
    import os
    import sys

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    import td_head

    rng = np.random.default_rng(0)
    feats = tmp_path / "features"
    feats.mkdir()
    for i in range(40):
        np.savez(
            feats / f"c{i:02d}.npz",
            states=rng.normal(size=(4, 80, 8)).astype(np.float16),
            goals=rng.normal(size=(3, 80, 8)).astype(np.float16),
            goal_index=np.array([1, 2, 3]),
        )
    out = {}
    for n in (0, 9):
        o = tmp_path / f"head{n}"
        args = ["td_head.py", "--features", str(feats), "--out", str(o), "--epochs", "2", "--device", "cpu"]
        monkeypatch.setattr(sys, "argv", args + (["--n-train", str(n)] if n else []))
        td_head.main()
        with open(o / "results.json") as fh:
            out[n] = json.load(fh)["settings"]
        assert os.path.exists(o / "head.pt")
    assert out[0]["training clips"] == 36 and out[0]["epochs run"] == 2
    assert out[9]["training clips"] == 9 and out[9]["epochs run"] == 8  # 2 x 36 / 9: the same number of updates
    assert load_head(str(tmp_path / "head9" / "head.pt"))  # loads
