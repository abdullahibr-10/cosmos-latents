import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from plan_hidden import check_rows, falls, path_angles, plan_rows, rms, summary_md, write_table  # noqa: E402


def test_path_measures():
    t = torch.arange(4, dtype=torch.float32)
    straight = t[:, None, None] * torch.ones(1, 5, 3)  # every token moves along the same line
    tok, frame = path_angles(straight)
    assert abs(tok) < 1e-3 and abs(frame) < 1e-3
    zig = straight.clone()
    zig[1] += torch.tensor([0.0, 5.0, 0.0])
    tok, frame = path_angles(zig)
    assert tok > 60 and frame > 60
    assert falls(np.array([3.0, 2.0, 2.5, 1.0])) == 2 / 3
    a = torch.zeros(2, 3, 4)
    a[1] = 2.0
    np.testing.assert_allclose(rms(a, torch.zeros(3, 4)).numpy(), [0.0, 2.0], atol=1e-5)


def _record(rng, good):
    d = np.array([3.0, 2.0, 1.0, 0.2]) if good else rng.uniform(0, 3, size=4)
    return {
        "gripper_goal_distance": np.array([3.0, 2.0, 1.0, 0.0]),
        "block_goal_distance": d,
        "vae_goal_distance": rng.uniform(0, 3, size=4),
        "block_token_angle": 10.0,
        "block_frame_angle": 12.0,
        "vae_token_angle": 100.0,
        "vae_frame_angle": 105.0,
        "block_falls": falls(d),
        "vae_falls": 0.5,
        **{f"progress_{k}": p for k, p in (("real", 0.8), ("still", 0.1), ("cem", 0.7), ("gd", 0.75))},
        **{f"psnr_{k}": 20.0 for k in ("real", "still", "cem", "gd")},
        **{f"cost_{k}": c for k, c in (("real", 0.5), ("still", 0.9), ("cem", 0.4), ("gd", 0.6))},
        "cosine_cem": 0.9,
        "ratio_cem": 1.1,
        "cosine_gd": 0.8,
        "ratio_gd": 0.9,
    }


def test_summaries_and_table(tmp_path):
    rng = np.random.default_rng(0)
    recs = [_record(rng, True) for _ in range(5)]
    c = check_rows(recs)
    assert c["clips"] == 5 and c["block rho"] > 0.9 and c["block goal falls"] == 1.0 and c["vae frame angle"] == 105.0
    p = plan_rows(recs, ["cem", "gd"])
    assert p["cem"]["beats real"] == 1.0 and p["gd"]["beats real"] == 0.0 and p["real"]["progress"] == 0.8
    text = summary_md("run", {"check": c, "plans": p})
    assert "| block features | 5 |" in text and "| cem | 0.70 |" in text
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / "summary.json").write_text(json.dumps({"check": c, "plans": p}))
    out = tmp_path / "table.md"
    write_table([f"B={folder}"], str(out))
    t = out.read_text()
    assert "| B | 5 | 10.0 | 12.0 | 100% |" in t and "| B | gd | 0.75 |" in t
