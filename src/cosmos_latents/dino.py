"""DINOv2 features as used by "Temporal Straightening for Latent Planning": ViT-S/14, one vector per frame.

The CLS token (384 numbers) describes the whole image; the patch tokens (196 patches of 14 x 14 pixels, 384 numbers
each, here flattened to 75,264) keep where things are in the image. DINO-WM plans with the patch tokens.
"""

from __future__ import annotations

import logging
import os
import warnings
from collections.abc import Callable

import numpy as np
import torch
from torchvision import transforms

log = logging.getLogger(__name__)

# The paper's image transform (datasets/img_transforms.py), applied to frames in [0, 1].
TRANSFORM = transforms.Compose(
    [
        transforms.Resize(224, antialias=True),
        transforms.CenterCrop(224),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ]
)


def load_dino(device: str = "cpu", tokens: str = "cls") -> Callable[[torch.Tensor], torch.Tensor]:
    """Returns a function images [B, 3, 224, 224] -> features: CLS [B, 384], or with tokens="patch" the flattened
    patch tokens [B, 196 * 384]."""
    if tokens not in ("cls", "patch"):
        raise ValueError(f"tokens must be 'cls' or 'patch', got {tokens!r}")
    # DINOv2 switches to xFormers attention whenever xformers is importable; its kernels are CUDA and half-precision
    # only. The variable is read when the hub code is imported.
    os.environ.setdefault("XFORMERS_DISABLED", "1")
    try:
        torch.hub._validate_not_a_forked_repo = lambda *args: True  # avoids a GitHub API call, as the paper repo does
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="xFormers is", category=UserWarning)
            model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", trust_repo=True, verbose=False)
        model = model.to(device).eval()
        with torch.no_grad():
            model.forward_features(torch.zeros(1, 3, 224, 224, device=device))
        log.info("DINOv2 ViT-S/14 from torch.hub, %s tokens", tokens)
        if tokens == "patch":
            return lambda x: model.forward_features(x)["x_norm_patchtokens"].flatten(1)
        return lambda x: model.forward_features(x)["x_norm_clstoken"]
    except Exception as err:  # noqa: BLE001
        log.warning("torch.hub DINOv2 unavailable (%s); using facebook/dinov2-small from Hugging Face", err)
        from transformers import AutoModel

        model = AutoModel.from_pretrained("facebook/dinov2-small").to(device).eval()
        if tokens == "patch":
            return lambda x: model(pixel_values=x).last_hidden_state[:, 1:].flatten(1)
        return lambda x: model(pixel_values=x).pooler_output


@torch.no_grad()
def dino_features(
    frames: np.ndarray, embed: Callable, device: str = "cpu", batch: int = 16, size: int = 224
) -> np.ndarray:
    """[T, H, W, 3] uint8 -> [T, D] (D = 384 for the CLS token). `size` is the side of the image DINOv2 sees: 224 in
    the six-video comparison; the paper's world model resizes its 224 x 224 frames to 196 (encoder_transform in
    models/visual_world_model.py), which gives 14 x 14 patches."""
    out = []
    for s in range(0, len(frames), batch):
        x = torch.from_numpy(np.ascontiguousarray(frames[s : s + batch])).permute(0, 3, 1, 2).float() / 255.0
        x = TRANSFORM(x)
        if size != x.shape[-1]:
            x = transforms.functional.resize(x, [size, size], antialias=True)
        out.append(embed(x.to(device)).float().cpu().numpy())
    return np.concatenate(out)
