"""Video decoding, framing to the model resolution, and the pixel-frame / latent-frame bookkeeping."""

from __future__ import annotations

import math

import numpy as np
import torch
import torchvision.transforms.functional as TF

TEMPORAL_STRIDE = 4  # Wan2.1 VAE: latent frame 0 covers pixel frame 0, every later one covers 4 pixel frames


def read_video(path: str) -> np.ndarray:
    """Decode a video file to uint8 frames [T, H, W, 3]."""
    import mediapy

    return np.asarray(mediapy.read_video(path))


def usable_length(n_frames: int) -> int:
    """Largest 1 + 4k not above `n_frames`."""
    return 1 + TEMPORAL_STRIDE * ((n_frames - 1) // TEMPORAL_STRIDE)


def latent_length(n_frames: int) -> int:
    return 1 + (n_frames - 1) // TEMPORAL_STRIDE


def latent_frame_times(n_latent: int) -> list[int]:
    """Pixel frame at which each latent frame ends: 0, 4, 8, ..."""
    return [0] + [TEMPORAL_STRIDE * k for k in range(1, n_latent)]


def resize_and_crop(frames: np.ndarray, resolution: tuple[int, int]) -> torch.Tensor:
    """Scale to cover `resolution`, then center-crop. [T, H, W, 3] uint8 -> [T, 3, h, w] uint8.

    Same operations as `resize_input` in cosmos_predict2/_src/predict2/inference/video2world.py.
    """
    v = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2)
    h, w = v.shape[-2:]
    th, tw = resolution
    scale = max(tw / w, th / h)
    v = TF.resize(v, [math.ceil(scale * h), math.ceil(scale * w)])
    return TF.center_crop(v, list(resolution))


def letterbox(frames: np.ndarray, resolution: tuple[int, int]) -> torch.Tensor:
    """Scale to fit inside `resolution` and pad with the median border colour. [T, H, W, 3] -> [T, 3, h, w] uint8."""
    v = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2)
    h, w = v.shape[-2:]
    th, tw = resolution
    scale = min(th / h, tw / w)
    nh, nw = min(th, round(h * scale)), min(tw, round(w * scale))
    v = TF.resize(v, [nh, nw], antialias=True)
    f0 = v[0].float()
    border = torch.cat([f0[:, 0, :], f0[:, -1, :], f0[:, :, 0], f0[:, :, -1]], dim=1).median(dim=1).values
    out = border.round().to(torch.uint8).view(1, 3, 1, 1).expand(len(v), 3, th, tw).clone()
    top, left = (th - nh) // 2, (tw - nw) // 2
    out[:, :, top : top + nh, left : left + nw] = v
    return out


def pixel_trajectory(frames: np.ndarray, resolution: tuple[int, int]) -> np.ndarray:
    """Frames as points in pixel space after the model's framing: [T, 3 * h * w] in [-1, 1]."""
    return (resize_and_crop(frames, resolution).float().numpy() / 127.5 - 1.0).reshape(len(frames), -1)


def group_means(P: np.ndarray, n_latent: int) -> np.ndarray:
    """Frame 0, then the mean of each group of 4 frames: the pixel frames each latent frame covers."""
    s = TEMPORAL_STRIDE
    return np.stack([P[0]] + [P[1 + s * (k - 1) : 1 + s * k].mean(0) for k in range(1, n_latent)])


def to_model_video(frames: np.ndarray, resolution: tuple[int, int], fit: str = "crop") -> torch.Tensor:
    """[T, H, W, 3] uint8 -> model input [1, 3, T, h, w] uint8. `fit` is "crop" (the repo's convention) or "pad"."""
    if fit not in ("crop", "pad"):
        raise ValueError(f"fit must be 'crop' or 'pad', got {fit!r}")
    v = resize_and_crop(frames, resolution) if fit == "crop" else letterbox(frames, resolution)
    return v.unsqueeze(0).permute(0, 2, 1, 3, 4).contiguous()
