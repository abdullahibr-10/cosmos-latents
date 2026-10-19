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
