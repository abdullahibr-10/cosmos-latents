import math

import numpy as np
import pytest
import torch

from cosmos_latents.curvature import (
    curvature_loss,
    curvature_stats,
    latent_tokens,
    mean_turn_angle,
    one_step_x0,
    turn_cosines,
)
from cosmos_latents.metrics import turn_angles


def path(*points):
    """[T, D] points -> z [1, T, 1, D]."""
    return torch.tensor(points, dtype=torch.float32)[None, :, None, :]


def test_token_shapes():
    x = torch.randn(2, 16, 4, 32, 40)
    assert latent_tokens(x, "patch", 2).shape == (2, 4, 320, 64)
    assert latent_tokens(x, "frame").shape == (2, 4, 1, 16 * 32 * 40)
    assert latent_tokens(x, "pixel").shape == (2, 4, 1280, 16)
    with pytest.raises(ValueError):
        latent_tokens(x, "patch", 3)
    with pytest.raises(ValueError):
        latent_tokens(x, "cube")


def test_patch_tokens_keep_values_together():
    x = torch.arange(2 * 2 * 4 * 4, dtype=torch.float32).view(1, 2, 2, 4, 4)
    z = latent_tokens(x, "patch", 2)
    assert z.shape == (1, 2, 4, 8)
    # token 0 of frame 0 is the top-left 2x2 patch of both channels
    expected = torch.cat([x[0, c, 0, :2, :2].flatten() for c in range(2)])
    assert torch.equal(z[0, 0, 0], expected)


def test_straight_line_costs_nothing():
    z = path([0, 0], [1, 1], [2, 2], [3, 3])
    loss, cos, w = curvature_loss(z)
    assert loss.item() == pytest.approx(0.0, abs=1e-6)
    assert w.sum() == 2
    assert curvature_stats(cos, w).mean_angle == pytest.approx(0.0, abs=1e-3)


def test_right_angle_and_reversal():
    loss, cos, w = curvature_loss(path([0, 0], [1, 0], [1, 1]))
    assert loss.item() == pytest.approx(1.0)
    assert curvature_stats(cos, w).mean_angle == pytest.approx(90.0)
    loss, cos, w = curvature_loss(path([0.0], [1.0], [0.0]))
    assert loss.item() == pytest.approx(2.0)
    assert curvature_stats(cos, w).mean_angle == pytest.approx(180.0)


def test_short_steps_do_not_count():
    z = path([0, 0], [1, 0], [1, 0], [2, 0]).requires_grad_()  # the middle step has length 0
    loss, cos, w = curvature_loss(z, eps=1e-6)
    assert w.sum() == 0
    assert loss.item() == 0.0
    assert math.isnan(curvature_stats(cos, w).mean_angle)
    loss.backward()  # still connected to z


def test_mean_over_tokens_and_batch():
    straight = path([0, 0], [1, 0], [2, 0])
    corner = path([0, 0], [1, 0], [1, 1])
    z = torch.cat([straight, corner], dim=2)  # two tokens of one sample
    loss, _, _ = curvature_loss(z)
    assert loss.item() == pytest.approx(0.5)
    z = torch.cat([straight, corner], dim=0)  # two samples
    loss, _, _ = curvature_loss(z)
    assert loss.item() == pytest.approx(0.5)
    loss, _, _ = curvature_loss(z, sample_weight=torch.tensor([1.0, 0.0]))
    assert loss.item() == pytest.approx(0.0)
    loss, _, _ = curvature_loss(z, sample_weight=torch.tensor([0.0, 1.0]))
    assert loss.item() == pytest.approx(1.0)


def test_matches_numpy_metric_for_one_path():
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(6, 7))
    z = torch.tensor(pts, dtype=torch.float32)[None, :, None, :]
    cos, valid = turn_cosines(z)
    assert valid.all()
    deg = torch.rad2deg(torch.acos(cos))[0, :, 0].numpy()
    np.testing.assert_allclose(deg, turn_angles(pts), atol=1e-3)


def test_gradient_points_toward_straightness():
    z = path([0, 0], [1, 0], [1, 1]).requires_grad_()
    loss, _, _ = curvature_loss(z)
    loss.backward()
    with torch.no_grad():
        z2 = z - 0.1 * z.grad
    loss2, _, _ = curvature_loss(z2)
    assert loss2.item() < loss.item()


def test_one_step_x0_inverts_the_noising():
    torch.manual_seed(0)
    x0 = torch.randn(3, 16, 4, 8, 10)
    eps = torch.randn_like(x0)
    sigma = torch.tensor([0.1, 0.5, 0.9])
    s = sigma.view(-1, 1, 1, 1, 1)
    xt = (1 - s) * x0 + s * eps  # RectifiedFlow.get_interpolation(eps, x0, sigma)
    v = eps - x0
    torch.testing.assert_close(one_step_x0(xt, v, sigma), x0, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(one_step_x0(xt, v, sigma.view(-1, 1)), x0, atol=1e-5, rtol=1e-5)
    # a wrong velocity on frames 1 to 3 only moves frames 1 to 3
    v_wrong = v.clone()
    v_wrong[:, :, 1:] += 1.0
    hat = one_step_x0(xt, v_wrong, sigma)
    torch.testing.assert_close(hat[:, :, 0], x0[:, :, 0], atol=1e-5, rtol=1e-5)
    assert not torch.allclose(hat[:, :, 1:], x0[:, :, 1:])


def test_mean_turn_angle_of_a_latent():
    t = torch.arange(4, dtype=torch.float32).view(1, 1, 4, 1, 1)
    x = t * torch.randn(1, 16, 1, 32, 40)  # every token moves along a fixed direction
    assert mean_turn_angle(x, "frame") == pytest.approx(0.0, abs=1e-2)
    assert mean_turn_angle(x, "patch") == pytest.approx(0.0, abs=1e-2)
    # independent random frames: consecutive steps share a frame with opposite sign, cos -> -1/2, 120 degrees
    x = torch.randn(1, 16, 4, 32, 40)
    assert 115 < mean_turn_angle(x, "frame") < 125
