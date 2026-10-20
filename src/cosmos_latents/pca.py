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


def fit_view(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """First two principal components of the rows of X, for example every frame of many trajectories of one
    environment, so that several paths can be drawn in one 2-D view that none of them chose.

    Returns the mean [D], the components [2, D] and the share of the variance of X on each of them [2]. The sign of
    each component is fixed so that its largest score over X is positive.
    """
    X = X.astype(np.float64)
    mean = X.mean(0)
    U, S, Vt = np.linalg.svd(X - mean, full_matrices=False)
    components = Vt[:2].copy()
    for i in range(len(components)):
        scores = U[:, i] * S[i]
        if scores[np.abs(scores).argmax()] < 0:
            components[i] *= -1
    return mean, components, S[:2] ** 2 / max((S**2).sum(), 1e-30)


def all_scores(X: np.ndarray) -> np.ndarray:
    """The rows of X on all their principal components [N, rank]: a rotation of the centred rows, so every distance,
    step and angle between them is kept with at most N numbers per row (a compact, lossless copy of a short path)."""
    X = X.astype(np.float64)
    U, S, _ = np.linalg.svd(X - X.mean(0), full_matrices=False)
    tol = S[0] * 1e-12 if len(S) else 0.0
    keep = (tol < S) if tol > 0 else np.zeros(len(S), bool)
    return U[:, keep] * S[keep]


def project(z: np.ndarray, mean: np.ndarray, components: np.ndarray) -> np.ndarray:
    """Points [T, D] -> their coordinates [T, 2] in a view from `fit_view`."""
    return (z.astype(np.float64) - mean) @ components.T


def variance_in_view(z: np.ndarray, components: np.ndarray) -> float:
    """Share of a path's own variance (around its mean) that lies in the plane of the view."""
    X = z.astype(np.float64) - z.mean(0)
    return float(((X @ components.T) ** 2).sum() / max((X**2).sum(), 1e-30))


def path_pca(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One path on its own first two principal components: centred, projected, nothing else.

    Returns the 2-D scores [T, 2] and the share of the path's variance on PC1 and on PC2. The sign of each component
    is fixed so that its largest score is positive (the sign of a principal component is arbitrary).
    """
    X = z.astype(np.float64) - z.mean(0)
    U, S, _ = np.linalg.svd(X, full_matrices=False)
    P = np.zeros((len(X), 2))
    k = min(2, len(S))
    P[:, :k] = U[:, :k] * S[:k]
    for i in range(k):
        if P[np.abs(P[:, i]).argmax(), i] < 0:
            P[:, i] *= -1
    share = np.zeros(2)
    share[:k] = S[:k] ** 2 / max((S**2).sum(), 1e-30)
    return P, share
