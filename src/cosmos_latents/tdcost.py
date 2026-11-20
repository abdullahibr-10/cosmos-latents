"""A learned temporal-distance cost on a world model's features, after Temporal-Distance JEPA (arXiv 2607.25337).

A head maps the features of one frame to s; the distance from a state s to a goal g is directed (a metric residual
network, MRN):

    d(s, g) = |phi_sym(s) - phi_sym(g)| + max_k relu(phi_asym,k(s) - phi_asym,k(g))

and it is trained so that d equals the number of latent steps from the state to the goal along real clips
(Smooth L1), with a hinge that keeps goals of other clips at least `margin` away, so that frame position or
appearance alone cannot satisfy it:

    L = E_{t <= k} rho(d(s_t, g_k) - (k - t)) + E relu(margin - d(s_t, g'_k))

Here the states are the block features of the frames of a real clip and the goals are embedded the way the planner
embeds its goal (the last frame of a clip of the start frame and then the goal frame held still), so that training and
planning see the same two views.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from .planhead import PlanHead


def pool_tokens(f: torch.Tensor, grid: tuple[int, int] = (16, 20), k: int = 2) -> torch.Tensor:
    """Tokens [..., N, D] on a grid (h, w) averaged over k x k cells: [..., N / k^2, D]."""
    h, w = grid
    lead = f.shape[:-2]
    x = f.reshape(-1, h, w, f.shape[-1]).permute(0, 3, 1, 2)
    x = F.avg_pool2d(x, k)
    return x.permute(0, 2, 3, 1).reshape(*lead, (h // k) * (w // k), f.shape[-1])


class TDHead(torch.nn.Module):
    """Pooled tokens [B, T, N, C] on `grid` -> s [B, T, dim], and the directed distance between two such s."""

    def __init__(self, c_in: int, grid: tuple[int, int], dim: int = 128, width: int = 64, n_asym: int = 32):
        super().__init__()
        assert 0 < n_asym < dim
        self.net = PlanHead(c_in, grid, dim=dim, width=width, action_dim=0)
        self.config = dict(c_in=c_in, grid=tuple(grid), dim=dim, width=width, n_asym=n_asym)
        self.n_asym = n_asym

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.net(tokens)

    def distance(self, s: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        a = self.n_asym
        sym = (s[..., :-a] - g[..., :-a]).norm(dim=-1)
        asym = torch.relu(s[..., -a:] - g[..., -a:]).amax(dim=-1)
        return sym + asym


def td_loss(
    head: TDHead, states: torch.Tensor, goals: torch.Tensor, goal_index: torch.Tensor, margin: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(total, temporal term, hinge term) for states [B, T, N, C] (the frames of real clips) and goals [B, K, N, C]
    (goal k of a clip embedded at latent frame goal_index[k]); the hinge uses the goals of the next clip in the
    batch."""
    s = head(states)  # [B, T, dim]
    g = head(goals)  # [B, K, dim]
    t = torch.arange(s.shape[1], device=s.device)
    d = head.distance(s[:, :, None], g[:, None])  # [B, T, K]
    target = (goal_index[None, :] - t[:, None]).to(d.dtype)  # [T, K]
    use = target >= 0
    temporal = F.smooth_l1_loss(d[:, use], target[use].expand(d.shape[0], -1), reduction="mean")
    if s.shape[0] > 1:
        d_cross = head.distance(s[:, :, None], torch.roll(g, 1, dims=0)[:, None])
        hinge = torch.relu(margin - d_cross).mean()
    else:
        hinge = temporal * 0.0
    return temporal + hinge, temporal, hinge


@dataclasses.dataclass
class TDLog:
    epoch: int
    train: float
    val_temporal: float
    val_hinge: float


def fit_td(
    head: TDHead,
    train: tuple[np.ndarray, np.ndarray],
    val: tuple[np.ndarray, np.ndarray],
    goal_index: np.ndarray,
    margin: float = 4.0,
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 3e-4,
    seed: int = 0,
    device=None,
    log=print,
) -> list[TDLog]:
    """AdamW over `epochs` passes; (states [n, T, N, C], goals [n, K, N, C]) as arrays (float16 is fine). The head
    ends with the weights of the epoch with the lowest validation loss."""
    device = device or next(head.parameters()).device
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-3)
    gi = torch.as_tensor(goal_index, device=device)
    best, best_state, logs = math.inf, None, []

    def batches(arrays, order):
        for i in range(0, len(order), batch_size):
            j = order[i : i + batch_size]
            yield tuple(torch.as_tensor(a[j], dtype=torch.float32, device=device) for a in arrays)

    for epoch in range(1, epochs + 1):
        head.train()
        total, count = 0.0, 0
        for st, go in batches(train, rng.permutation(len(train[0]))):
            loss, _, _ = td_loss(head, st, go, gi, margin)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(st)
            count += len(st)
        head.eval()
        vt = vh = 0.0
        with torch.no_grad():
            for st, go in batches(val, np.arange(len(val[0]))):
                _, t_, h_ = td_loss(head, st, go, gi, margin)
                vt += float(t_) * len(st)
                vh += float(h_) * len(st)
        vt, vh = vt / max(len(val[0]), 1), vh / max(len(val[0]), 1)
        logs.append(TDLog(epoch, total / count, vt, vh))
        if vt + vh < best:
            best, best_state = vt + vh, {k: v.detach().clone() for k, v in head.state_dict().items()}
        log(f"epoch {epoch:3d} | train {total / count:.4f} | val temporal {vt:.4f} hinge {vh:.4f}")
    if best_state is not None:
        head.load_state_dict(best_state)
    head.eval()
    return logs


@torch.no_grad()
def evaluate_td(head: TDHead, states: np.ndarray, goals: np.ndarray, goal_index: np.ndarray, margin: float) -> dict:
    """On held-out clips: the Spearman agreement of d(s_t, g_k) with the steps k - t (t <= k), the mean error in
    steps, the share of other clips' goals at least `margin` away, and the mean distance to them."""
    device = next(head.parameters()).device
    s = head(torch.as_tensor(states, dtype=torch.float32, device=device))
    g = head(torch.as_tensor(goals, dtype=torch.float32, device=device))
    d = head.distance(s[:, :, None], g[:, None]).cpu().numpy()  # [n, T, K]
    target = goal_index[None, :] - np.arange(s.shape[1])[:, None]
    use = target >= 0
    pred = d[:, use].ravel()
    true = np.broadcast_to(target[use], d[:, use].shape).ravel()
    cross = head.distance(s[:, :, None], torch.roll(g, 1, dims=0)[:, None]).cpu().numpy()
    return {
        "clips": int(len(states)),
        "rho steps": float(spearmanr(pred, true).statistic),
        "error steps": float(np.abs(pred - true).mean()),
        "cross apart": float((cross >= margin).mean()),
        "cross distance": float(cross.mean()),
    }


def save_head(head: TDHead, path: str, extra: dict | None = None) -> None:
    torch.save({"state_dict": head.state_dict(), "config": head.config, **(extra or {})}, path)


def load_head(path: str, device="cpu") -> TDHead:
    saved = torch.load(path, map_location="cpu", weights_only=False)
    head = TDHead(**{**saved["config"], "grid": tuple(saved["config"]["grid"])})
    head.load_state_dict(saved["state_dict"])
    return head.to(device).eval()
