import json
import os
import subprocess
import sys

import numpy as np
import pytest

from cosmos_latents.planner import (
    GRIPPER,
    SUMMARY_COLUMNS,
    action_std,
    cem,
    costs,
    psnr,
    score,
    summarize,
    table,
    translation_agreement,
)

SCRIPTS = os.path.join(os.path.dirname(__file__), "..", "scripts")
ENV = {
    **os.environ,
    "PYTHONPATH": os.pathsep.join(filter(None, [os.path.join(SCRIPTS, "..", "src"), os.environ.get("PYTHONPATH")])),
}


def toy_world(actions: np.ndarray) -> np.ndarray:
    """A readout that is the hand position: frame 0 at the origin, then the position after every 4 actions."""
    pos = np.cumsum(actions[:, :3], axis=0)
    return np.concatenate([np.zeros((1, 3)), pos[3::4]])


def test_costs_and_score():
    s = np.array([[0.0, 0.0], [3.0, 0.0], [0.0, 4.0], [1.0, 1.0]])
    goal = np.array([1.0, 1.0])
    path, end = costs(s, goal)
    assert end == 0.0 and path == pytest.approx((np.hypot(2, 1) + np.hypot(1, 3)) / 3)
    sc = score(lambda a: s, np.zeros((12, 7)), goal)
    assert sc.end_cost == 0.0 and sc.actions.dtype == np.float32


def test_cem_moves_towards_the_goal_and_keeps_the_gripper():
    rng = np.random.default_rng(0)
    real = np.zeros((12, 7), np.float32)
    real[:, :3] = rng.normal(size=3) * 0.3  # a constant velocity
    real[:, GRIPPER] = 0.7
    goal = toy_world(real)[-1]
    result = cem(toy_world, goal, steps=12, std=np.full(7, 0.3), gripper=0.7, samples=24, rounds=3, seed=1)
    assert result.evaluations == 72
    assert np.all(result.best.actions[:, GRIPPER] == 0.7)
    first = min(c.path_cost for c in result.rounds[0])
    assert result.best.path_cost <= first
    still_cost = score(toy_world, np.zeros((12, 7)), goal).end_cost
    assert result.best.end_cost < 0.5 * still_cost
    cos, ratio = translation_agreement(result.best.actions, real)
    assert cos > 0.8 and 0.5 < ratio < 1.5


def test_translation_agreement_and_prior():
    a = np.zeros((4, 7))
    a[:, 0] = 1.0
    b = np.zeros((4, 7))
    b[:, 0] = 2.0
    assert translation_agreement(a, b) == (pytest.approx(1.0), pytest.approx(0.5))
    assert all(np.isnan(translation_agreement(a, np.zeros((4, 7)))))
    std = action_std([np.ones((5, 7)), -np.ones((5, 7))])
    np.testing.assert_allclose(std, 1.0)


def test_psnr():
    a = np.full((3, 8, 8), 100, np.uint8)
    assert psnr(a, a) == float("inf")
    b = a.copy()
    b[0, 0, 0] = 110
    assert 50 < psnr(a, b) < 80


def test_summary_table_and_the_table_mode(tmp_path):
    clips = [
        dict(
            cost_real=1.0,
            cost_planned=0.8,
            cost_still=2.0,
            progress_real=0.9,
            progress_planned=0.7,
            progress_still=0.0,
            translation_cosine=0.9,
            length_ratio=1.1,
            psnr_real=25.0,
            psnr_planned=22.0,
            psnr_still=18.0,
        ),
        dict(
            cost_real=1.0,
            cost_planned=1.2,
            cost_still=2.0,
            progress_real=0.8,
            progress_planned=0.6,
            progress_still=0.1,
            translation_cosine=0.5,
            length_ratio=0.7,
            psnr_real=24.0,
            psnr_planned=21.0,
            psnr_still=17.0,
        ),
    ]
    s = summarize(clips)
    assert s["clips"] == 2 and s["planned beats real"] == 0.5 and s["cost planned"] == pytest.approx(1.0)
    text = table([{"run": "x", **s}])
    assert text.splitlines()[0].count("|") == len(SUMMARY_COLUMNS) + 1
    assert text.splitlines()[2].startswith("| x | 2 | 1.00 | 1.00 | 2.00 | 50% |")
    run = tmp_path / "released"
    run.mkdir()
    (run / "summary.json").write_text(json.dumps({"settings": {}, "summary": s}))
    out = tmp_path / "table.md"
    subprocess.run(
        [sys.executable, os.path.join(SCRIPTS, "plan_test.py"), "--table", f"released={run}", "--out", str(out)],
        check=True,
        capture_output=True,
        env=ENV,
    )
    assert "| released | 2 |" in out.read_text()


def test_velocity_proposals_find_a_constant_velocity_demonstration():
    """Over several demonstrations: velocity proposals end closer to the goal than independent steps for the same
    budget, point the right way and have about the right length; the path cost alone makes them overshoot."""
    std = np.full(7, 0.3)
    end_steps, end_velocity, cos_v, ratio_v, ratio_path = [], [], [], [], []
    for seed in range(5):
        rng = np.random.default_rng(seed)
        real = np.zeros((12, 7), np.float32)
        real[:, :3] = rng.normal(size=3) * 0.2  # a constant velocity within the proposal's range
        real[:, GRIPPER] = 0.2
        goal = toy_world(real)[-1]
        kw = dict(steps=12, std=std, gripper=0.2, samples=32, rounds=3, seed=seed, cost="both")
        steps = cem(toy_world, goal, proposal="steps", **kw)
        velocity = cem(toy_world, goal, proposal="velocity", **kw)
        assert steps.evaluations == velocity.evaluations == 96
        assert velocity.best.params.shape == (1, 7)
        assert np.all(velocity.best.actions[:, GRIPPER] == 0.2)
        end_steps.append(steps.best.end_cost)
        end_velocity.append(velocity.best.end_cost)
        c, r = translation_agreement(velocity.best.actions, real)
        cos_v.append(c)
        ratio_v.append(r)
        early = cem(toy_world, goal, proposal="velocity", **{**kw, "cost": "path"})
        ratio_path.append(translation_agreement(early.best.actions, real)[1])
    assert np.mean(end_velocity) < np.mean(end_steps)
    assert np.mean(cos_v) > 0.95
    assert 0.85 < np.mean(ratio_v) < 1.15
    assert np.mean(ratio_path) > np.mean(ratio_v)  # the path cost rewards arriving early
    # the per-step noise is there and small
    a = velocity.best.actions[:, :3]
    assert 0 < np.abs(a - a.mean(0)).mean() < 0.3 * 0.3 * 2
    # two segments allow a change of direction
    two = cem(toy_world, goal, proposal="velocity", segments=2, **kw)
    assert two.best.params.shape == (2, 7)
    with pytest.raises(ValueError):
        cem(toy_world, goal, steps=12, std=std, gripper=0.2, proposal="jumps")


def test_segment_expansion():
    from cosmos_latents.planner import expand_velocity, segment_of_step

    np.testing.assert_array_equal(segment_of_step(12, 1), np.zeros(12, int))
    np.testing.assert_array_equal(segment_of_step(12, 3), np.repeat([0, 1, 2], 4))
    params = np.array([[1.0] * 7, [2.0] * 7])
    a = expand_velocity(params, 12, np.zeros((12, 7)), gripper=0.5)
    assert a.shape == (12, 7) and a[0, 0] == 1.0 and a[11, 0] == 2.0 and np.all(a[:, GRIPPER] == 0.5)
