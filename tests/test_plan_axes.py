import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from plan_axes import distance_weights, motion_from_start, pair_motion, ridge_r2  # noqa: E402


def _clips(rng, n=60, t=5):
    states, grips = [], []
    for _ in range(n):
        s = np.cumsum(rng.normal(size=(t, 6)) * [0.02, 0.02, 0.02, 0.1, 0.1, 0.1], axis=0)
        states.append(s)
        grips.append(rng.uniform(0, 1, size=t))
    return states, grips


def test_motion_wraps_angles_and_pairs_cover_all_frames():
    s = np.zeros((3, 6))
    s[1, 5], s[2, 5] = 3.0, -3.0  # yaw 3 then -3: a step of 0.28 through pi, not -6
    g = np.array([0.0, 0.5, 1.0])
    m = motion_from_start(s, g)
    assert m.shape == (2, 7) and np.isclose(m[1, 5], -3.0) and np.isclose(m[1, 6], 1.0)
    idx, pm = pair_motion(s, g)
    assert idx.tolist() == [[0, 1], [0, 2], [1, 2]]
    assert np.isclose(pm[2, 5], 2 * np.pi - 6.0)


def test_a_representation_blind_to_rotation():
    """A representation that is a linear map of the position only: R2 near 1 on x, y, z and near 0 on the angles;
    its distance grows with x, y, z and not with the angles."""
    rng = np.random.default_rng(0)
    mix = rng.normal(size=(3, 16))
    states, grips = _clips(rng)
    rep = [s[:, :3] @ mix for s in states]
    chg = np.concatenate([r[1:] - r[:1] for r in rep])
    mot = np.concatenate([motion_from_start(s, g) for s, g in zip(states, grips)])
    half = len(chg) // 2
    r2 = ridge_r2(chg[:half], mot[:half], chg[half:], mot[half:])
    assert np.all(r2[:3] > 0.99) and np.all(r2[3:] < 0.2)
    d2, pm = [], []
    for r, s, g in zip(rep, states, grips):
        idx, m = pair_motion(s, g)
        d2.append(((r[idx[:, 1]] - r[idx[:, 0]]) ** 2).sum(1))
        pm.append(m)
    w = distance_weights(np.concatenate(d2), np.concatenate(pm), mot.std(0))
    assert w.max() == 1.0 and np.all(w[:3] > 0.05) and np.all(w[3:] < 0.05)
