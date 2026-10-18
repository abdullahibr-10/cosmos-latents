import numpy as np
import pytest

from cosmos_latents.video import (
    group_means,
    latent_frame_times,
    latent_length,
    letterbox,
    resize_and_crop,
    to_model_video,
    usable_length,
)


def test_frame_bookkeeping():
    assert usable_length(52) == 49
    assert latent_length(49) == 13
    assert latent_frame_times(4) == [0, 4, 8, 12]


def test_resize_and_crop_covers_the_target():
    frames = np.zeros((3, 256, 256, 3), np.uint8)
    assert tuple(resize_and_crop(frames, (256, 320)).shape) == (3, 3, 256, 320)


def test_letterbox_keeps_the_whole_frame():
    frames = np.full((2, 224, 224, 3), 200, np.uint8)
    frames[:, :8] = 0  # a dark strip along the top edge of the image
    out = letterbox(frames, (176, 320)).numpy()
    assert out.shape == (2, 3, 176, 320)
    left = (320 - 176) // 2
    assert (out[:, :, :, :left] == 200).all()  # padding takes the median border colour
    assert (out[:, :, :4, left : left + 176] < 50).all()  # the strip at the image edge is kept
    assert (resize_and_crop(frames, (176, 320)).numpy()[:, :, :4] > 150).all()  # cropping cuts it away


def test_to_model_video_layout():
    frames = np.zeros((5, 64, 64, 3), np.uint8)
    assert tuple(to_model_video(frames, (32, 48), "pad").shape) == (1, 3, 5, 32, 48)
    with pytest.raises(ValueError):
        to_model_video(frames, (32, 48), "stretch")


def test_group_means():
    P = np.arange(9, dtype=float)[:, None]
    np.testing.assert_allclose(group_means(P, 3)[:, 0], [0.0, 2.5, 6.5])
