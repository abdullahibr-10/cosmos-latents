import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from straighten_angles import COLUMNS, PLANNING_COLUMNS, summarize, table, token_curvature  # noqa: E402

C, T, H, W = 16, 4, 8, 10


def latent(points: np.ndarray) -> np.ndarray:
    """[T, D] float16, as exp_denoiser.py stores a flattened latent."""
    return points.astype(np.float16)


def write(folder, name, z_real, z_gen, x0_steps=None, sigmas=None, state=None):
    if state is None:  # the end effector moves along a line, speeding up (no tied distances), one row per pixel frame
        state = np.outer(np.arange(13, dtype=np.float64) ** 2, np.array([1.0, 0.5, 0.0]))
    np.savez_compressed(
        os.path.join(folder, f"{name}.npz"),
        z_real=latent(z_real),
        z_gen=latent(z_gen),
        x0_steps=np.zeros(0) if x0_steps is None else x0_steps.astype(np.float16),
        sigmas=np.zeros(0) if sigmas is None else np.asarray(sigmas),
        n_cond=np.array(1),
        latent_shape=np.array([C, T, H, W]),
        guidance=np.array(0.0),
        state=state,
    )


def test_token_curvature_of_a_straight_latent_is_zero():
    rng = np.random.default_rng(0)
    direction = rng.normal(size=C * H * W)
    z = np.outer(np.arange(T, dtype=np.float32), direction)
    loss, angle = token_curvature(z, (C, T, H, W))
    assert loss == pytest.approx(0.0, abs=1e-6)
    assert angle == pytest.approx(0.0, abs=1e-2)


def test_summary_of_straight_generations_against_bent_real_clips(tmp_path):
    rng = np.random.default_rng(1)
    d = C * H * W
    steps = np.array([0.9, 0.5, 0.1])
    for i in range(3):
        real = rng.normal(size=(T, d))  # independent points: about 120 degrees
        gen = np.outer(np.arange(T) ** 2, rng.normal(size=d)) + rng.normal(size=d)  # a straight line, speeding up
        x0 = np.stack([rng.normal(size=(T, d)), rng.normal(size=(T, d)), gen])  # bent, bent, straight at the end
        write(tmp_path, f"clip{i}", real, gen, x0, steps)
    row = summarize(str(tmp_path))
    assert row["clips"] == 3
    assert 110 < row["frame real (deg)"] < 130
    assert row["frame generated (deg)"] == pytest.approx(0.0, abs=0.5)
    assert row["clips straighter than real"] == 1.0
    assert row["mean difference (deg)"] < -100
    assert row["token generated (deg)"] == pytest.approx(0.0, abs=0.5)
    assert row["curvature loss generated"] == pytest.approx(0.0, abs=1e-3)
    assert row["curvature loss real"] > 1.0
    assert row["x0_hat frame at sigma 0.9 (deg)"] > 100
    assert row["x0_hat frame at the last step (deg)"] == pytest.approx(0.0, abs=0.5)
    # a straight latent path along a straight end-effector path: distances agree, the goal gets closer every step
    assert row["rho generated"] == pytest.approx(1.0)
    assert row["goal distance falls generated"] == pytest.approx(1.0)
    assert row["rho real"] < 0.9
    text = table([{"run": "test", **row}])
    assert text.splitlines()[0].count("|") == len(COLUMNS) + 1
    assert "| test | 3 |" in text
    planning = table([{"run": "test", **row}], PLANNING_COLUMNS)
    assert planning.splitlines()[2].startswith("| test | 3 | ") and "| 1.00 | " in planning and "| 100% |" in planning


def test_outputs_without_recorded_steps(tmp_path):
    rng = np.random.default_rng(2)
    write(tmp_path, "clip", rng.normal(size=(T, C * H * W)), rng.normal(size=(T, C * H * W)))
    row = summarize(str(tmp_path))
    assert row["clips"] == 1
    assert np.isnan(row["x0_hat frame at the last step (deg)"])


def test_missing_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        summarize(str(tmp_path / "nothing"))
