"""Curvature loss of latent paths, the per-token cosine loss of *Temporal Straightening for Latent Planning*.

A latent [B, C, T, H, W] becomes tokens z [B, T, N, D]: N paths of T points each, one point per latent frame. Steps
d_k = z_{k+1} - z_k, and every pair of consecutive steps costs 1 - cos(d_k, d_{k+1}): 0 on a straight path, 1 at a
right angle, 2 on a reversal. The loss is the mean over all pairs whose two steps are both longer than `eps`, as in
the paper's code. `metrics.turn_angles` is the same quantity in degrees (with a relative threshold) for one path.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from einops import rearrange

TOKEN_MODES = ("patch", "frame", "pixel")


def latent_tokens(x: torch.Tensor, mode: str = "patch", patch: int = 2) -> torch.Tensor:
    """[B, C, T, H, W] -> [B, T, N, D].

    patch: N = (H/patch)(W/patch) tokens of D = C*patch*patch values, the token grid of the DiT when patch = 2.
    frame: N = 1 token of D = C*H*W values, the whole frame as one point (how Exp 1 to 3 measured the angles).
    pixel: N = H*W tokens of D = C values.
    """
    if mode == "patch":
        if x.shape[-2] % patch or x.shape[-1] % patch:
            raise ValueError(f"latent {tuple(x.shape)} is not divisible into {patch}x{patch} patches")
        return rearrange(x, "b c t (h p) (w q) -> b t (h w) (c p q)", p=patch, q=patch)
    if mode == "frame":
        return rearrange(x, "b c t h w -> b t 1 (c h w)")
    if mode == "pixel":
        return rearrange(x, "b c t h w -> b t (h w) c")
    raise ValueError(f"unknown token mode {mode!r}, expected one of {TOKEN_MODES}")


def turn_cosines(z: torch.Tensor, eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    """Cosine between consecutive steps of every token path, [B, T-2, N], and which pairs count (both steps > eps).

    Computed in float64: a cosine near 1 loses its angle in float32 (acos is steep there), and the tensors are small.
    """
    if z.shape[1] < 3:
        raise ValueError(f"a path needs at least 3 points to turn, got T = {z.shape[1]}")
    z = z.double()
    d = z[:, 1:] - z[:, :-1]  # [B, T-1, N, D]
    n = d.norm(dim=-1)  # [B, T-1, N]
    dot = (d[:, :-1] * d[:, 1:]).sum(-1)
    cos = dot / (n[:, :-1] * n[:, 1:]).clamp_min(eps * eps)
    valid = (n[:, :-1] > eps) & (n[:, 1:] > eps)
    return cos.clamp(-1.0, 1.0), valid


def curvature_loss(
    z: torch.Tensor, eps: float = 1e-6, sample_weight: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mean of 1 - cos over the counted pairs of all tokens: (loss, cos [B, T-2, N], weight [B, T-2, N]).

    `sample_weight` [B] (0 or 1, or soft) selects or weights the samples of the batch. The weight of a pair is 0 when
    one of its steps is shorter than `eps`. With no weight anywhere the loss is 0, still connected to `z`. Nothing
    here synchronises with the GPU; `curvature_stats` does, so call it only when logging.
    """
    cos, valid = turn_cosines(z, eps)
    w = valid.double()
    if sample_weight is not None:
        w = w * sample_weight.double().view(-1, 1, 1)
    loss = ((1.0 - cos) * w).sum() / w.sum().clamp_min(1.0)
    return loss.float(), cos, w


@dataclass
class CurvatureStats:
    """Numbers to log next to the loss: the mean turn angle in degrees over the weighted pairs, the share of pairs
    that count, and how many pairs the batch has."""

    mean_angle: float
    valid_fraction: float
    pairs: int


@torch.no_grad()
def curvature_stats(cos: torch.Tensor, weight: torch.Tensor) -> CurvatureStats:
    total = weight.sum()
    if total.item() <= 0:
        return CurvatureStats(float("nan"), 0.0, int(cos.numel()))
    angle = torch.rad2deg(torch.acos(cos))
    return CurvatureStats(float((angle * weight).sum() / total), float((weight > 0).float().mean()), int(cos.numel()))


def one_step_x0(xt: torch.Tensor, vt_pred: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """The denoiser's estimate of the clean latent from one pass, x0_hat = x_sigma - sigma * v_hat, in float32.

    NVIDIA's rectified flow noises x0 to x_sigma = (1 - sigma) x0 + sigma eps and predicts v = eps - x0, so the
    estimate is exact when v_hat is. `sigma` is [B] or [B, 1], one level per clip.
    """
    return xt.float() - sigma.float().view(-1, 1, 1, 1, 1) * vt_pred.float()


@torch.no_grad()
def mean_turn_angle(x: torch.Tensor, mode: str = "frame", patch: int = 2, eps: float = 1e-6) -> float:
    """Mean turn angle in degrees of a latent [B, C, T, H, W] seen as `mode` tokens. For logging."""
    _, cos, w = curvature_loss(latent_tokens(x, mode, patch), eps)
    return curvature_stats(cos, w).mean_angle
