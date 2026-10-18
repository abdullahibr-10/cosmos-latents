"""2-D views of trajectories. Only for display: every number is computed in the full space."""

from __future__ import annotations

import numpy as np


def shared_view(paths: list[np.ndarray]) -> tuple[list[np.ndarray], float]:
    """Project several paths onto their joint first two principal components.

    Returns the 2-D points of each path and the share of the joint variance the two components keep.
    """
    X = np.concatenate(paths).astype(np.float64)
    X -= X.mean(0)
    U, S, _ = np.linalg.svd(X, full_matrices=False)
    scores = U[:, :2] * S[:2]
    kept = float((S[:2] ** 2).sum() / max((S**2).sum(), 1e-30))
    bounds = np.cumsum([0] + [len(p) for p in paths])
    return [scores[a:b] for a, b in zip(bounds[:-1], bounds[1:])], kept


def project_2d(paths: list[np.ndarray]) -> list[np.ndarray]:
    """Project several paths onto their joint first two principal components."""
    return shared_view(paths)[0]


def path_view(z: np.ndarray) -> tuple[np.ndarray, float]:
    """One path on its own first two principal components, translated to start at the origin, rotated to end on
    the positive x axis and scaled to unit extent. A straight path maps onto the x axis.

    Returns the 2-D points and the share of the path's variance the two components keep.
    """
    X = z.astype(np.float64) - z.mean(0)
    _, S, Vt = np.linalg.svd(X, full_matrices=False)
    P = X @ Vt[:2].T
    kept = float((S[:2] ** 2).sum() / max((S**2).sum(), 1e-30))
    P -= P[0]
    end = P[-1]
    if np.linalg.norm(end) > 1e-9 * max(np.abs(P).max(), 1e-30):
        c, s = end / np.linalg.norm(end)
        P = P @ np.array([[c, -s], [s, c]])
    return P / max(np.abs(P).max(), 1e-30), kept
