import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from plan_compare import compare, load_run, load_runs, paired, sign_test, table  # noqa: E402


def _write(folder, values, rng):
    os.makedirs(folder, exist_ok=True)
    for i, v in enumerate(values):
        np.savez(
            os.path.join(folder, f"{i}.npz"),
            progress_cem=np.array(v),
            cosine_cem=np.array(rng.normal()),
            psnr_cem=np.array(20.0),
            block_goal_distance=np.zeros(4),  # arrays are left out
            checkpoint="x",
        )


def test_paired_comparison(tmp_path):
    rng = np.random.default_rng(0)
    control = rng.uniform(0, 0.2, size=40)
    _write(tmp_path / "control", control, rng)
    _write(tmp_path / "treated", control + 0.1 + rng.normal(size=40) * 0.02, rng)
    t, c = load_run(str(tmp_path / "treated")), load_run(str(tmp_path / "control"))
    assert len(t) == 40 and "block_goal_distance" not in t["0"] and "checkpoint" not in t["0"]
    rows = compare(t, c, ["cem", "gd"])
    prog = next(r for r in rows if r["measure"] == "progress")
    assert prog["holds"] and prog["share"] > 0.95 and prog["p"] < 1e-6 and abs(prog["diff"] - 0.1) < 0.02
    psnr = next(r for r in rows if r["measure"] == "psnr end")
    assert not psnr["holds"] and np.isnan(psnr["p"])  # no clip differs
    assert all(r["planner"] == "cem" for r in rows)  # no gd values in the files
    assert "| cem | progress | 40 |" in table("t against c", rows)
    m, lo, hi = paired(np.array([1.0, 1.0, 1.0]))
    assert m == lo == hi == 1.0
    assert sign_test(np.array([1.0, -1.0, 0.0]), True)[0] == 1 / 3


def test_runs_are_averaged_per_clip_and_joined(tmp_path):
    rng = np.random.default_rng(0)
    _write(tmp_path / "seed0", [0.1, 0.2], rng)
    _write(tmp_path / "seed1", [0.3, 0.4], rng)
    os.makedirs(tmp_path / "more")
    np.savez(tmp_path / "more" / "7.npz", progress_cem=np.array(0.9))
    r = load_runs([str(tmp_path / "seed0"), str(tmp_path / "seed1"), str(tmp_path / "more")])
    assert sorted(r) == ["0", "1", "7"]
    assert abs(r["0"]["progress_cem"] - 0.2) < 1e-12 and abs(r["1"]["progress_cem"] - 0.3) < 1e-12
    assert r["7"] == {"progress_cem": 0.9}
