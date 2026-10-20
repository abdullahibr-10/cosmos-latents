import numpy as np
import pytest

from cosmos_latents.metrics import turn_angles
from cosmos_latents.pca import all_scores, fit_view, path_pca, project, project_2d, shared_view, variance_in_view


def test_all_scores_keep_distances_and_angles():
    z = np.cumsum(np.random.default_rng(7).normal(size=(12, 500)), axis=0)
    s = all_scores(z)
    assert s.shape[1] <= len(z)
    d = lambda a: np.linalg.norm(a[:, None] - a[None], axis=-1)  # noqa: E731
    np.testing.assert_allclose(d(s), d(z), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(turn_angles(s), turn_angles(z), atol=1e-6)


def test_fit_view_keeps_shapes_in_its_plane():
    rng = np.random.default_rng(6)
    basis = np.linalg.qr(rng.normal(size=(40, 2)))[0].T
    cloud = rng.normal(size=(500, 2)) * [3.0, 1.0] @ basis + 7.0
    mean, components, share = fit_view(cloud)
    assert share.sum() == pytest.approx(1.0) and share[0] > share[1]
    line = np.outer(np.linspace(-1, 1, 9), basis[0]) + 7.0
    P = project(line, mean, components)
    d = lambda a: np.linalg.norm(a[:, None] - a[None], axis=-1)  # noqa: E731
    np.testing.assert_allclose(d(P), d(line), atol=1e-9)  # a path in the plane keeps its shape
    assert variance_in_view(line, components) == pytest.approx(1.0)
    off = np.outer(np.linspace(-1, 1, 9), np.linalg.qr(rng.normal(size=(40, 3)))[0][:, 2])
    assert variance_in_view(off + line, components) < 1.0


def test_straight_path_lies_on_pc1():
    w = np.random.default_rng(1).normal(size=20)
    z = np.outer(np.linspace(0, 1, 7), w)
    P, share = path_pca(z)
    np.testing.assert_allclose(P[:, 1], 0.0, atol=1e-9)
    np.testing.assert_allclose(np.abs(np.diff(P[:, 0])), np.linalg.norm(w) / 6)  # raw scale, evenly spaced
    np.testing.assert_allclose(share, [1.0, 0.0], atol=1e-12)


def test_planar_path_keeps_its_shape_and_all_variance():
    t = np.linspace(0, np.pi, 9)
    basis = np.linalg.qr(np.random.default_rng(2).normal(size=(30, 2)))[0].T
    xy = np.c_[np.cos(t), np.sin(t)]
    P, share = path_pca(xy @ basis + 5.0)
    assert share.sum() == pytest.approx(1.0)
    d = lambda a: np.linalg.norm(a[:, None] - a[None], axis=-1)  # noqa: E731
    np.testing.assert_allclose(d(P), d(xy), atol=1e-9)  # only centred and rotated or mirrored


def test_component_signs_do_not_depend_on_the_input_sign():
    z = np.random.default_rng(5).normal(size=(10, 6))
    P, _ = path_pca(z)
    Q, _ = path_pca(-z)
    np.testing.assert_allclose(P, Q, atol=1e-9)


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
