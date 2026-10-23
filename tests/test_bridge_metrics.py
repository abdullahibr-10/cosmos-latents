import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from bridge_metrics import clips_of, frames_of, frechet, fvd_difference, mean_with_interval, pixel_scores  # noqa: E402


class Rollout(dict):
    files = property(lambda self: list(self))


def numbered(t: int) -> np.ndarray:
    """Frame i is filled with the value i, so a frame shows which time step it belongs to."""
    return np.repeat(np.arange(t, dtype=np.uint8)[:, None, None, None], 3, axis=-1) * np.ones((t, 4, 5, 3), np.uint8)


def test_frames_line_up_with_the_real_ones():
    gt = numbered(25)  # frame 0 + two chunks of 12
    chunks = np.stack([gt[0:13], gt[12:25]])  # chunk 2 starts from the last frame of chunk 1
    f = frames_of(Rollout(chunks=chunks, gt=gt, recon=gt))
    np.testing.assert_array_equal(f["pred"], gt[1:])  # frame 0 left out, every frame at its own time
    np.testing.assert_array_equal(f["held"], np.repeat(gt[:1], 24, axis=0))
    stitched = f["nvidia_concat"][:, 0, 0, 0]  # the benchmark's stitching: start frame repeated, last frame lost
    np.testing.assert_array_equal(stitched, [*range(1, 13), 12, *range(13, 24)])


def test_identical_frames_score_perfectly():
    frames = np.random.default_rng(0).integers(0, 255, (3, 32, 40, 3), dtype=np.uint8)
    s = pixel_scores(frames, frames)
    assert s["psnr"] == np.inf and s["psnr_gray"] == np.inf
    assert s["ssim"] == pytest.approx(1.0) and s["ssim_rgb"] == pytest.approx(1.0)


def test_psnr_of_a_known_error():
    a = np.full((2, 16, 16, 3), 100, np.uint8)
    s = pixel_scores(a + 5, a)  # every pixel off by 5
    assert s["psnr"] == pytest.approx(10 * np.log10(255**2 / 25))


def test_frechet_distance():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(500, 8))
    assert frechet(x, x) == pytest.approx(0.0, abs=1e-6)
    assert frechet(x + 2.0, x) == pytest.approx(8 * 4.0, rel=1e-6)  # only the means differ


@pytest.mark.parametrize("n, m, d", [(300, 200, 20), (60, 40, 100)])  # more clips than features, and fewer
def test_frechet_matches_the_matrix_square_root(n, m, d):
    import scipy.linalg

    rng = np.random.default_rng(2)
    a = rng.normal(size=(n, d)) @ rng.normal(size=(d, d))
    b = rng.normal(size=(m, d)) @ rng.normal(size=(d, d)) + 0.5
    sa, sb = np.cov(a, rowvar=False, bias=True), np.cov(b, rowvar=False, bias=True)
    root = scipy.linalg.sqrtm(sa @ sb)
    root = root[0] if isinstance(root, tuple) else root
    reference = np.square(a.mean(0) - b.mean(0)).sum() + np.trace(sa + sb - 2 * np.real(root))
    assert frechet(a, b) == pytest.approx(reference, rel=1e-6)


def test_fvd_difference_flags_a_shift_but_not_chance():
    rng = np.random.default_rng(3)
    real = rng.normal(size=(100, 8))
    a = [rng.normal(size=(1, 8)) for _ in range(100)]
    b = [rng.normal(size=(1, 8)) for _ in range(100)]  # the same distribution as a
    fa, fb, lo, hi = fvd_difference(a, b, real, 400, np.random.default_rng(0))
    assert lo < 0 < hi and lo <= fb - fa <= hi
    fa, fb, lo, hi = fvd_difference(a, [x + 0.5 for x in b], real, 400, np.random.default_rng(0))
    assert fb - fa > hi  # b moved away from the real clips


def test_clips_and_intervals():
    frames = numbered(24)
    assert [len(c) for c in clips_of(frames, 0)] == [24]
    assert [len(c) for c in clips_of(frames, 10)] == [10, 10]
    mean, lo, hi = mean_with_interval(np.arange(10.0), 500, np.random.default_rng(0))
    assert mean == 4.5 and lo < mean < hi
    assert mean_with_interval(np.array([1.0, np.inf]), 10, np.random.default_rng(0))[0] == np.inf
