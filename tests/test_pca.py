import numpy as np
import pytest

from cosmos_latents.pca import path_view, project_2d, shared_view


def test_straight_path_lies_on_the_x_axis():
    z = np.outer(np.linspace(0, 1, 7), np.random.default_rng(1).normal(size=20))
    P, kept = path_view(z)
    np.testing.assert_allclose(P[0], 0.0, atol=1e-12)
    np.testing.assert_allclose(P[:, 1], 0.0, atol=1e-9)
    assert P[-1, 0] == pytest.approx(1.0)
    assert kept == pytest.approx(1.0)


def test_planar_path_keeps_all_variance_and_unit_extent():
    t = np.linspace(0, np.pi, 9)
    basis = np.linalg.qr(np.random.default_rng(2).normal(size=(30, 2)))[0].T
    z = np.c_[np.cos(t), np.sin(t)] @ basis
    P, kept = path_view(z)
    assert kept == pytest.approx(1.0)
    assert np.abs(P).max() == pytest.approx(1.0)
    assert abs(P[-1, 1]) < 1e-9 and P[-1, 0] > 0


def test_joint_projection_splits_back_per_path():
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=(5, 8)), rng.normal(size=(7, 8))
    pa, pb = project_2d([a, b])
    assert pa.shape == (5, 2) and pb.shape == (7, 2)


def test_shared_view_keeps_the_joint_variance():
    rng = np.random.default_rng(4)
    basis = np.linalg.qr(rng.normal(size=(12, 2)))[0].T
    a, b = rng.normal(size=(5, 2)) @ basis, rng.normal(size=(6, 2)) @ basis
    (pa, pb), kept = shared_view([a, b])
    assert pa.shape == (5, 2) and pb.shape == (6, 2)
    assert kept == pytest.approx(1.0)
