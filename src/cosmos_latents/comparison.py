"""Collects the trajectories of the PCA comparison written by scripts/pca_paths.py, adding DINOv2 features."""

from __future__ import annotations

import os

import numpy as np

from .data import Sample
from .dino import dino_features, load_dino

STAGE_KEYS = {"base": ("enc", "base"), "action": ("action",)}


def load_paths(out_dir: str, samples: list[Sample], device: str = "cpu") -> dict[str, dict[str, np.ndarray]]:
    """`{sample id: {"dino" | "enc" | "base" | "action": trajectory [T, D]}}`; DINOv2 features are cached in
    `<out_dir>/dino/`. Stages that have not run are missing from the inner dict."""
    os.makedirs(os.path.join(out_dir, "dino"), exist_ok=True)
    embed = None
    paths = {}
    for s in samples:
        cache = os.path.join(out_dir, "dino", f"{s.id}.npy")
        if not os.path.exists(cache):
            embed = embed or load_dino(device)
            np.save(cache, dino_features(s.frames, embed, device))
        paths[s.id] = {"dino": np.load(cache)}
        for stage, keys in STAGE_KEYS.items():
            f = os.path.join(out_dir, "cosmos", f"{s.id}.{stage}.npz")
            if os.path.exists(f):
                with np.load(f) as x:
                    paths[s.id].update({k: x[f"z_{k}"] for k in keys})
    return paths
