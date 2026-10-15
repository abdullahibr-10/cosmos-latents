"""Trajectory metrics. A trajectory is an array [T, D]: one point per (latent) frame."""

from __future__ import annotations

import numpy as np


def steps(z: np.ndarray) -> np.ndarray:
    return z[1:] - z[:-1]


def turn_angles(z: np.ndarray, rel_eps: float = 1e-3) -> np.ndarray:
    """Angle in degrees between consecutive steps: 0 straight, 90 unrelated, 180 reversal.

    Pairs involving a step shorter than `rel_eps` times the median step length are left out.
    """
    v = steps(z.astype(np.float64))
    if len(v) < 2:
        return np.zeros(0)
    n = np.linalg.norm(v, axis=1)
    thr = rel_eps * max(np.median(n), 1e-12)
    cos = (v[:-1] * v[1:]).sum(1) / np.maximum(n[:-1] * n[1:], 1e-12)
    ok = (n[:-1] > thr) & (n[1:] > thr)
    return np.degrees(np.arccos(np.clip(cos[ok], -1, 1)))


def mean_turn_angle(z: np.ndarray) -> float:
    a = turn_angles(z)
    return float(a.mean()) if len(a) else float("nan")


def goal_distance(z: np.ndarray) -> np.ndarray:
    """Squared distance of every point to the last one, relative to the first: 1 at the start, 0 at the goal."""
    d = ((z.astype(np.float64) - z[-1].astype(np.float64)) ** 2).sum(1)
    return d / max(d[0], 1e-30)


def decreasing_share(d: np.ndarray) -> float:
    """Share of steps in which `d` decreases."""
    return float((np.diff(d) < 0).mean()) if len(d) > 1 else float("nan")


def pair_distances(z: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distances between every pair of frames, in latent space and in state space."""
    i, j = np.triu_indices(len(z), k=1)
    return np.linalg.norm(z[i] - z[j], axis=1), np.linalg.norm(s[i] - s[j], axis=1)


def spearman_distance(z: np.ndarray, s: np.ndarray) -> float:
    """Rank correlation between latent distance and state distance over all frame pairs."""
    from scipy.stats import spearmanr

    dz, ds = pair_distances(z, s)
    return float(spearmanr(dz, ds).correlation) if len(dz) > 2 else float("nan")


def latent_states(state: np.ndarray, n_latent: int) -> np.ndarray:
    """Per-pixel-frame states -> one per latent frame: frame 0, then the last frame of each group of 4."""
    idx = [min(i, len(state) - 1) for i in [0] + [4 * k for k in range(1, n_latent)]]
    return state[idx]
