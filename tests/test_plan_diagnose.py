import json
import os
import subprocess
import sys

import numpy as np

SCRIPTS = os.path.join(os.path.dirname(__file__), "..", "scripts")
ENV = {
    **os.environ,
    "PYTHONPATH": os.pathsep.join(filter(None, [os.path.join(SCRIPTS, "..", "src"), os.environ.get("PYTHONPATH")])),
}


def write_clip(folder, name, cost_planned, end_planned, cost_real, end_real, psnr_planned, psnr_real, ratio):
    np.savez(
        os.path.join(folder, f"{name}.npz"),
        cost_planned=cost_planned,
        end_cost_planned=end_planned,
        cost_real=cost_real,
        end_cost_real=end_real,
        psnr_planned=psnr_planned,
        psnr_real=psnr_real,
        length_ratio=ratio,
    )


def test_search_short_against_cost_fooled(tmp_path):
    run = tmp_path / "released"
    run.mkdir()
    (run / "summary.json").write_text(json.dumps({"settings": {"cost": "both"}, "summary": {}}))
    write_clip(run, "a", 0.30, 0.30, 0.20, 0.20, 18.0, 24.0, 0.8)  # costs more than the demonstration: search short
    write_clip(run, "b", 0.20, 0.20, 0.22, 0.22, 18.0, 24.0, 1.6)  # cheaper, but the frame is wrong: cost fooled
    write_clip(run, "c", 0.20, 0.20, 0.22, 0.22, 23.5, 24.0, 1.0)  # cheaper and the frame is right
    write_clip(run, "d", 0.20, 0.30, 0.24, 0.22, 18.0, 24.0, 1.4)  # path cheaper, "both" dearer: search short
    out = tmp_path / "d.md"
    subprocess.run(
        [sys.executable, os.path.join(SCRIPTS, "plan_diagnose.py"), "--plans", f"released={run}", "--out", str(out)],
        check=True,
        capture_output=True,
        env=ENV,
    )
    text = out.read_text()
    assert "| released | 4 | 50% | 25% | 25% | 1.60 | 1.10 |" in text


def test_goal_check_on_synthetic_clips(tmp_path):
    """A head trained on a toy latent: the goal check runs and reports one row per set."""
    sys.path.insert(0, os.path.dirname(__file__))
    from test_planhead import D, write_clips

    rng = np.random.default_rng(9)
    mixing = rng.normal(size=(9, D))
    write_clips(tmp_path / "real", 40, rng, mixing)
    out = tmp_path / "out"
    subprocess.run(
        [
            sys.executable,
            os.path.join(SCRIPTS, "plan_head.py"),
            "--train",
            str(tmp_path / "real"),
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
    md = tmp_path / "d.md"
    subprocess.run(
        [sys.executable, os.path.join(SCRIPTS, "plan_diagnose.py"), "--head", str(out), "--out", str(md)],
        check=True,
        capture_output=True,
        env=ENV,
    )
    text = md.read_text()
    assert "| held-out real | 4 |" in text and "| train | 36 |" in text
