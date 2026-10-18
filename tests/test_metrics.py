import numpy as np
import pytest

from cosmos_latents.metrics import (
    decreasing_share,
    goal_distance,
    latent_states,
    mean_turn_angle,
    spearman_distance,
    turn_angles,
)


def test_straight_line_has_zero_turn():
    z = np.outer(np.arange(10.0), np.ones(5))
    np.testing.assert_allclose(turn_angles(z), 0.0, atol=1e-4)


def test_right_angles_and_reversals():
    square = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]], float)
    np.testing.assert_allclose(turn_angles(square), 90.0)
    back_and_forth = np.array([[0.0], [1.0], [0.0], [1.0]])
    np.testing.assert_allclose(turn_angles(back_and_forth), 180.0)


def test_steps_near_zero_are_left_out():
    z = np.array([[0, 0], [1, 0], [1, 0], [2, 0]], float)
    assert len(turn_angles(z)) == 0


def test_short_paths():
    assert len(turn_angles(np.zeros((2, 3)))) == 0
    assert np.isnan(mean_turn_angle(np.zeros((2, 3))))


def test_turn_angle_ignores_scale_and_rotation():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(12, 6))
    q, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    np.testing.assert_allclose(turn_angles(3.0 * z @ q), turn_angles(z))


def test_spearman_is_one_for_a_scaled_embedding():
    rng = np.random.default_rng(1)
    s = rng.normal(size=(8, 3))
    z = 4.0 * s @ np.linalg.qr(rng.normal(size=(3, 3)))[0]
    assert spearman_distance(z, s) == pytest.approx(1.0)


def test_latent_states_pick_frame_zero_then_every_fourth():
    state = np.arange(49)[:, None]
    np.testing.assert_array_equal(latent_states(state, 13)[:, 0], np.arange(0, 49, 4))


def test_goal_distance_on_a_straight_path():
    z = np.outer(np.arange(5.0), np.ones(3))
    np.testing.assert_allclose(goal_distance(z), [1, 9 / 16, 4 / 16, 1 / 16, 0])
    assert decreasing_share(goal_distance(z)) == 1.0


def test_goal_distance_detects_a_detour():
    z = np.array([[0.0, 0], [-1, 0], [1, 0], [2, 0]])
    assert decreasing_share(goal_distance(z)) == pytest.approx(2 / 3)
