"""A planning readout on frozen latents: the post hoc form of the action-consistency loss (loss C).

A small head g maps every latent frame, given as the DiT's token grid, to a vector s of `dim` values. The head and a
matrix W of unit-norm columns are trained so that, along a real clip,
    s_k - s_{k-1} ~ W A_k                           (action consistency: a step is linear in the 4 actions between
                                                    the two latent frames, 28 numbers)
    corr(|s_i - s_j|, |p_i - p_j|) ~ 1 over frame pairs   (distance alignment with the end-effector position p, the
                                                    correlation loss of SCALE)
The unit-norm columns keep the steps of s as large as W A, so s cannot shrink to a constant. Nothing asks the path of
s to be straight; its turn angle is measured afterwards. The same head reads tokens of any width: 2 x 2 patches of
the VAE latent (64 values, `curvature.latent_tokens`) or the 2048 values a DiT block leaves per token.

`scripts/plan_head.py` trains the head on real clips and evaluates it, next to the raw latent and the end effector
itself, on held-out real clips and on generated clips of every checkpoint.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .metrics import decreasing_share, goal_distance, latent_states, mean_turn_angle, spearman_distance
from .video import TEMPORAL_STRIDE

ACTION_DIM = 7  # NVIDIA's Bridge actions: translation (3) and rotation (3) in the gripper's frame, scaled by 20,
# and the gripper state
CHUNK = TEMPORAL_STRIDE * ACTION_DIM  # the actions between two latent frames, flattened
ACTION_SCALE = 20.0


def gripper_delta(actions: np.ndarray, gripper: np.ndarray) -> np.ndarray:
    """The actions with the gripper state of the later frame replaced by the change of the gripper state. A state
    is no step: W A has to be matched by s_k - s_{k-1}, and with a column of unit norm a constant gripper state
    would ask for a drift of s at constant pose. Only the readout sees this form; the model takes the state."""
    a = np.array(actions, np.float32)
    g = np.asarray(gripper, np.float64)
    a[:, 6] = (g[1:] - g[:-1])[: len(a)]
    return a


def chunk_actions(actions: np.ndarray, n_latent: int) -> np.ndarray:
    """Actions per pixel step [Tp - 1, 7] -> per latent step [n_latent - 1, 28]: the 4 actions between latent frame
    k - 1 (pixel frame 4(k - 1)) and k (pixel frame 4k), flattened; missing actions at the end count as zero, as
    `scripts/exp_denoiser.py` pads them for the model."""
    need = TEMPORAL_STRIDE * (n_latent - 1)
    a = np.zeros((need, actions.shape[1]), np.float32)
    m = min(need, len(actions))
    a[:m] = actions[:m]
    return a.reshape(n_latent - 1, -1)


def world_actions(state: np.ndarray, gripper: np.ndarray) -> np.ndarray:
    """Pose differences in the world frame [T - 1, 7], the shape of NVIDIA's actions (`cosmos.bridge_actions`), but
    not turned into the gripper's frame: translation and rotation (wrapped to [-pi, pi]) scaled by 20, then the
    gripper state of the later frame. A control: a readout of the absolute pose is exactly linear in these."""
    state = np.asarray(state, np.float64)
    d = np.diff(state[:, :6], axis=0) * ACTION_SCALE
    d[:, 3:6] = (d[:, 3:6] + math.pi * ACTION_SCALE) % (2 * math.pi * ACTION_SCALE) - math.pi * ACTION_SCALE
    return np.concatenate([d, np.asarray(gripper, np.float64)[1:, None]], axis=1).astype(np.float32)


def euler_to_rotm(euler: torch.Tensor) -> torch.Tensor:
    """Rotation matrices [..., 3, 3] from Euler angles [..., 3] in NVIDIA's convention (dataset_utils.euler2rotm):
    R = Rz(gamma) Ry(beta) Rx(alpha) for angles (alpha, beta, gamma)."""
    a, b, c = euler.unbind(-1)
    one, zero = torch.ones_like(a), torch.zeros_like(a)
    rx = torch.stack([one, zero, zero, zero, a.cos(), -a.sin(), zero, a.sin(), a.cos()], -1).view(*a.shape, 3, 3)
    ry = torch.stack([b.cos(), zero, b.sin(), zero, one, zero, -b.sin(), zero, b.cos()], -1).view(*a.shape, 3, 3)
    rz = torch.stack([c.cos(), -c.sin(), zero, c.sin(), c.cos(), zero, zero, zero, one], -1).view(*a.shape, 3, 3)
    return rz @ ry @ rx


def integrate_actions(actions: torch.Tensor, scale: float = ACTION_SCALE) -> torch.Tensor:
    """Gripper positions [B, K + 1, 3] from NVIDIA's actions [B, K, 7], which are the translation and the rotation
    from one frame to the next in the gripper's own frame, scaled by `scale`: p_k = p_{k-1} + R_{k-1} t_k and
    R_k = R_{k-1} Rot(r_k), from the origin with the identity orientation. The start pose is unknown, so the positions
    are the recorded ones rotated and shifted together, and every distance between two of them is the recorded one.
    The gripper column is not used."""
    a = actions.detach().to(torch.float64) / scale
    b = a.shape[0]
    rot = torch.eye(3, dtype=a.dtype, device=a.device).expand(b, 3, 3)
    pos = torch.zeros(b, 3, dtype=a.dtype, device=a.device)
    out = [pos]
    for k in range(a.shape[1]):
        pos = pos + (rot @ a[:, k, :3, None])[..., 0]
        rot = rot @ euler_to_rotm(a[:, k, 3:6])
        out.append(pos)
    return torch.stack(out, 1).float()


def latent_positions(pos: torch.Tensor, n_latent: int) -> torch.Tensor:
    """Per-pixel-frame positions [B, Tp, 3] -> one per latent frame [B, n_latent, 3]: frame 0, then the last frame
    of each group of 4 (`metrics.latent_states`); a frame past the end repeats the last one."""
    idx = [min(i, pos.shape[1] - 1) for i in [0] + [TEMPORAL_STRIDE * k for k in range(1, n_latent)]]
    return pos[:, idx]


def fold_actions(chunks: np.ndarray) -> np.ndarray:
    """Chunked actions [K, 28] -> their sum over the clip as one action [7]: the total displacement."""
    return np.asarray(chunks, np.float64).reshape(-1, ACTION_DIM).sum(0)


@dataclasses.dataclass
class Clip:
    """One clip at latent frame rate: `tokens` [T, N, C] for the head, `raw` [T, D] (the flattened latent, or the
    token mean for a DiT block's tokens) for the raw readout, the end-effector position `pos` [T, 3] and the chunked
    actions [T - 1, 28]. `pose` [T, 7] is the full gripper pose when the states have it (x, y, z, roll, pitch, yaw
    unwrapped along the clip, gripper); `target` [T, D], when set, replaces `pos` as what the distance alignment
    matches (`pose_targets`)."""

    name: str
    tokens: np.ndarray
    raw: np.ndarray
    pos: np.ndarray
    actions: np.ndarray
    grid: tuple[int, int]
    pose: np.ndarray | None = None
    target: np.ndarray | None = None

    @property
    def frames(self) -> int:
        return len(self.tokens)


def latent_pose(state: np.ndarray, gripper: np.ndarray | None, t: int) -> np.ndarray | None:
    """The pose [t, 7] at the latent frames (x, y, z, roll, pitch, yaw unwrapped along the clip, gripper), or None
    when the states have no angles or there is no gripper state."""
    state = np.asarray(state, np.float64)
    if gripper is None or state.shape[1] < 6:
        return None
    st = latent_states(state[:, :6], t)
    g = latent_states(np.asarray(gripper, np.float64)[:, None], t)
    return np.concatenate([st[:, :3], np.unwrap(st[:, 3:6], axis=0), g], axis=1)


def pose_scale(clips: list[Clip]) -> np.ndarray:
    """Spread [7] of the pose's motion from frame 0 over the frames of the clips: the unit each axis is counted in."""
    d = np.concatenate([c.pose[1:] - c.pose[:1] for c in clips if c.pose is not None and c.frames >= 2])
    return np.maximum(d.std(0), 1e-8)


def pose_targets(clips: list[Clip], scale: np.ndarray) -> list[Clip]:
    """The clips with the pose divided by `scale` as the target of the distance alignment, so that a typical motion
    along any axis counts the same. Clips without a pose are refused."""
    missing = [c.name for c in clips if c.pose is None]
    if missing:
        raise ValueError(f"{len(missing)} clips have no pose (states without angles or no gripper), e.g. {missing[0]}")
    return [dataclasses.replace(c, target=c.pose / scale) for c in clips]


def clip_from_latent(
    name: str,
    z: np.ndarray,
    shape: tuple[int, ...],
    state: np.ndarray,
    actions: np.ndarray,
    patch: int = 2,
    gripper: np.ndarray | None = None,
) -> Clip:
    """A clip from a flattened latent z [T, C*h*w] with latent shape (C, _, h, w), per-pixel-frame states [Tp, >= 3]
    and actions [Tp - 1, 7]."""
    from .curvature import latent_tokens

    c, _, h, w = (int(v) for v in shape)
    t = len(z)
    x = torch.from_numpy(np.ascontiguousarray(z, dtype=np.float32)).view(t, c, h, w).permute(1, 0, 2, 3)[None]
    tokens = np.ascontiguousarray(latent_tokens(x, "patch", patch)[0].numpy())
    pos = latent_states(np.asarray(state, np.float64)[:, :3], t)
    # the tokens hold the latent's values in another order; distances, angles and linear fits do not see the order
    return Clip(
        name,
        tokens,
        tokens.reshape(t, -1),
        pos,
        chunk_actions(actions, t),
        (h // patch, w // patch),
        latent_pose(state, gripper, t),
    )


def clip_from_tokens(
    name: str,
    tokens: np.ndarray,
    grid: tuple[int, int],
    state: np.ndarray,
    actions: np.ndarray,
    gripper: np.ndarray | None = None,
) -> Clip:
    """A clip from a DiT block's tokens [T, N, C] on a token grid (h, w)."""
    tokens = np.asarray(tokens, np.float32)
    t = len(tokens)
    pos = latent_states(np.asarray(state, np.float64)[:, :3], t)
    return Clip(
        name,
        tokens,
        tokens.mean(1),
        pos,
        chunk_actions(actions, t),
        tuple(int(v) for v in grid),
        latent_pose(state, gripper, t),
    )


class PlanHead(nn.Module):
    """Tokens [B, T, N, C] on a grid (h, w) -> s [B, T, dim], and W [dim, 28] with unit-norm columns.

    Per token a linear layer to `width` values, then two stride-2 convolutions over the grid (so that where the arm
    is still counts), and a two-layer MLP."""

    def __init__(self, c_in: int, grid: tuple[int, int], dim: int = 128, width: int = 64, action_dim: int = CHUNK):
        """`action_dim` 0 leaves W out: the head for the distance term alone (loss C inside the DiT, straighten.py)."""
        super().__init__()
        self.grid = tuple(grid)
        self.embed = nn.Linear(c_in, width)
        self.conv = nn.Sequential(
            nn.Conv2d(width, width, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(width, width, 3, stride=2, padding=1),
            nn.GELU(),
        )
        h, w = (math.ceil(math.ceil(v / 2) / 2) for v in self.grid)
        self.out = nn.Sequential(nn.Linear(width * h * w, 256), nn.GELU(), nn.Linear(256, dim))
        self.V = nn.Parameter(torch.randn(dim, action_dim) / math.sqrt(dim)) if action_dim > 0 else None

    @property
    def W(self) -> torch.Tensor:
        assert self.V is not None, "this head has no action matrix (action_dim 0)"
        return self.V / self.V.norm(dim=0, keepdim=True).clamp_min(1e-6)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        b, t, n, c = tokens.shape
        if n != self.grid[0] * self.grid[1]:
            raise ValueError(f"{n} tokens do not fill the grid {self.grid}")
        x = F.gelu(self.embed(tokens.reshape(b * t, n, c)))
        x = x.transpose(1, 2).reshape(b * t, -1, *self.grid)
        x = self.conv(x).flatten(1)
        return self.out(x).view(b, t, -1)


def distance_alignment(s: torch.Tensor, pos: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Mean over clips of 1 - Pearson correlation between |s_i - s_j| and |p_i - p_j| over the pairs of valid frames
    (clips with fewer than 3 valid frames are left out); s [B, T, dim], pos [B, T, 3], valid [B, T]."""
    ds = torch.cdist(s, s)
    dp = torch.cdist(pos, pos)
    t = s.shape[1]
    pair = valid[:, :, None] & valid[:, None, :] & torch.triu(torch.ones(t, t, dtype=torch.bool, device=s.device), 1)
    n = pair.sum((1, 2)).clamp_min(1).to(s.dtype)
    use = pair.sum((1, 2)) >= 3
    if not bool(use.any()):
        return s.sum() * 0.0
    w = pair.to(s.dtype)
    mx = (ds * w).sum((1, 2)) / n
    my = (dp * w).sum((1, 2)) / n
    x = (ds - mx[:, None, None]) * w
    y = (dp - my[:, None, None]) * w
    cov = (x * y).sum((1, 2))
    r = cov / ((x * x).sum((1, 2)).sqrt() * (y * y).sum((1, 2)).sqrt()).clamp_min(1e-8)
    return (1.0 - r[use]).mean()


def action_consistency(s: torch.Tensor, actions: torch.Tensor, W: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Mean over valid steps of |s_k - s_{k-1} - W A_k|^2; s [B, T, dim], actions [B, T - 1, 28], valid [B, T]."""
    step = valid[:, 1:] & valid[:, :-1]
    err = ((s[:, 1:] - s[:, :-1] - actions @ W.T) ** 2).sum(-1)
    return (err * step).sum() / step.sum().clamp_min(1)


def plan_loss(
    head: PlanHead,
    tokens: torch.Tensor,
    actions: torch.Tensor,
    pos: torch.Tensor,
    valid: torch.Tensor,
    lambda_dist: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(total, action consistency, distance alignment) of a padded batch."""
    s = head(tokens)
    act = action_consistency(s, actions, head.W, valid)
    dist = distance_alignment(s, pos, valid) if lambda_dist else act.detach() * 0.0
    return act + lambda_dist * dist, act, dist


def batch_tensors(clips: list[Clip], device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Clips of different lengths padded to the longest: tokens [B, T, N, C], actions [B, T - 1, 28], what the
    distance alignment matches [B, T, D] (the clips' `target` when set, else `pos`), valid [B, T]."""
    t = max(c.frames for c in clips)
    n, c_in = clips[0].tokens.shape[1:]
    tokens = torch.zeros(len(clips), t, n, c_in)
    actions = torch.zeros(len(clips), t - 1, clips[0].actions.shape[1])
    ref = [c.pos if c.target is None else c.target for c in clips]
    pos = torch.zeros(len(clips), t, ref[0].shape[1])
    valid = torch.zeros(len(clips), t, dtype=torch.bool)
    for i, clip in enumerate(clips):
        k = clip.frames
        tokens[i, :k] = torch.from_numpy(clip.tokens)
        actions[i, : k - 1] = torch.from_numpy(clip.actions)
        pos[i, :k] = torch.from_numpy(ref[i].astype(np.float32))
        valid[i, :k] = True
    return tokens.to(device), actions.to(device), pos.to(device), valid.to(device)


@dataclasses.dataclass
class TrainLog:
    epoch: int
    train_act: float
    train_dist: float
    val_act: float
    val_dist: float


def fit_head(
    head: PlanHead,
    train: list[Clip],
    val: list[Clip],
    epochs: int = 100,
    batch_size: int = 64,
    lr: float = 1e-3,
    lambda_dist: float = 1.0,
    seed: int = 0,
    device=None,
    log=print,
) -> list[TrainLog]:
    """Adam over `epochs` passes of the training clips; the head ends with the weights of the epoch with the lowest
    validation loss (the training clips' when there are no validation clips)."""
    device = device or next(head.parameters()).device
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    best, best_state, logs = math.inf, None, []
    for epoch in range(1, epochs + 1):
        head.train()
        order = rng.permutation(len(train))
        sums = np.zeros(2)
        count = 0
        for i in range(0, len(order), batch_size):
            batch = [train[j] for j in order[i : i + batch_size]]
            total, act, dist = plan_loss(head, *batch_tensors(batch, device), lambda_dist)
            opt.zero_grad(set_to_none=True)
            total.backward()
            opt.step()
            sums += (float(act.detach()) * len(batch), float(dist.detach()) * len(batch))
            count += len(batch)
        v_act, v_dist = evaluate_loss(head, val or train, batch_size, lambda_dist, device)
        logs.append(TrainLog(epoch, sums[0] / count, sums[1] / count, v_act, v_dist))
        score = v_act + lambda_dist * v_dist
        if score < best:
            best, best_state = score, {k: v.detach().clone() for k, v in head.state_dict().items()}
        log(
            f"epoch {epoch:3d} | train act {sums[0] / count:.4f} dist {sums[1] / count:.4f} | "
            f"val act {v_act:.4f} dist {v_dist:.4f}{' *' if score == best else ''}"
        )
    if best_state is not None:
        head.load_state_dict(best_state)
    head.eval()
    return logs


@torch.no_grad()
def evaluate_loss(
    head: PlanHead, clips: list[Clip], batch_size: int, lambda_dist: float, device
) -> tuple[float, float]:
    head.eval()
    sums, count = np.zeros(2), 0
    for i in range(0, len(clips), batch_size):
        batch = clips[i : i + batch_size]
        _, act, dist = plan_loss(head, *batch_tensors(batch, device), lambda_dist)
        sums += (float(act) * len(batch), float(dist) * len(batch))
        count += len(batch)
    return tuple(sums / max(count, 1))


@torch.no_grad()
def head_states(head: PlanHead, clip: Clip, device=None) -> np.ndarray:
    """s [T, dim] of one clip."""
    device = device or next(head.parameters()).device
    return head(torch.from_numpy(clip.tokens)[None].to(device))[0].cpu().numpy().astype(np.float64)


# Readouts: a function clip -> s [T, d] and a matrix W [d, 28] so that s_k - s_{k-1} ~ W A_k.


def fit_linear(states: list[np.ndarray], actions: list[np.ndarray], alpha: float = 1e-3) -> np.ndarray:
    """W [d, 28] of the ridge fit s_k - s_{k-1} ~ W A_k over all steps of the clips, accumulated clip by clip (the
    raw latent has 20,480 values per frame)."""
    k = actions[0].shape[1]
    g, c = np.zeros((k, k)), None
    for s, a in zip(states, actions):
        a = np.asarray(a, np.float64)
        ds = np.diff(np.asarray(s, np.float64), axis=0)
        g += a.T @ a
        c = a.T @ ds if c is None else c + a.T @ ds
    g = g + alpha * np.trace(g) / k * np.eye(k)
    return np.linalg.solve(g, c).T


@dataclasses.dataclass
class Readout:
    name: str
    states: callable  # Clip -> s [T, d] float64
    W: np.ndarray  # [d, 28]


def r_squared(states: list[np.ndarray], actions: list[np.ndarray], W: np.ndarray) -> float:
    """1 - residual / variance of the steps s_k - s_{k-1} against W A_k over all steps of the clips."""
    res, sq, total, n = 0.0, 0.0, None, 0
    for s, a in zip(states, actions):
        ds = np.diff(np.asarray(s, np.float64), axis=0)
        res += ((ds - np.asarray(a, np.float64) @ W.T) ** 2).sum()
        sq += (ds**2).sum()
        total = ds.sum(0) if total is None else total + ds.sum(0)
        n += len(ds)
    if n == 0:
        return float("nan")
    var = sq - (total**2).sum() / n  # sum of squared deviations from the mean step
    return float(1.0 - res / max(var, 1e-30))


def recover_total_action(s: np.ndarray, W: np.ndarray, W_pinv: np.ndarray | None = None) -> np.ndarray:
    """The total action [7] a planner with linear dynamics would read off the clip: the least-norm chunked actions
    with sum W A = s_T - s_0, folded into one action. `W_pinv` is the pseudo-inverse of W, computed when not given."""
    if W_pinv is None:
        W_pinv = np.linalg.pinv(W)
    return fold_actions((W_pinv @ (s[-1] - s[0]))[None])


def translation_error(recovered: np.ndarray, real: np.ndarray) -> tuple[float, float]:
    """(relative error, cosine) of the recovered total translation against the real one, both [7]."""
    r, t = recovered[:3], real[:3]
    nt = np.linalg.norm(t)
    if nt < 1e-9:
        return float("nan"), float("nan")
    return float(np.linalg.norm(r - t) / nt), float(r @ t / max(np.linalg.norm(r) * nt, 1e-30))


def evaluate_readout(readout: Readout, clips: list[Clip]) -> dict[str, float]:
    """What a planner needs, mean over clips: rho (Spearman agreement of state distance with end-effector distance),
    the turn angle of the path of s, the share of steps along which the distance to the last frame falls, the action
    R^2 over all steps, and the error of the total translation recovered from s_T - s_0 (median, and mean cosine)."""
    states = [readout.states(c) for c in clips]
    rho = [spearman_distance(s, c.pos) for s, c in zip(states, clips) if c.frames >= 3]
    angle = [mean_turn_angle(s) for s in states if len(s) >= 3]
    falls = [decreasing_share(goal_distance(s)) for s in states if len(s) >= 2]
    err, cos = [], []
    W_pinv = np.linalg.pinv(readout.W)
    for s, c in zip(states, clips):
        e, k = translation_error(recover_total_action(s, readout.W, W_pinv), fold_actions(c.actions))
        err.append(e)
        cos.append(k)
    return {
        "clips": len(clips),
        "frames": float(np.mean([c.frames for c in clips])),
        "rho": float(np.nanmean(rho)) if rho else float("nan"),
        "turn angle (deg)": float(np.nanmean(angle)) if angle else float("nan"),
        "goal distance falls": float(np.nanmean(falls)) if falls else float("nan"),
        "action R2": r_squared(states, [c.actions for c in clips], readout.W),
        "translation error": float(np.nanmedian(err)) if err else float("nan"),
        "translation cosine": float(np.nanmean(cos)) if cos else float("nan"),
    }


COLUMNS = [
    "set",
    "readout",
    "clips",
    "frames",
    "rho",
    "turn angle (deg)",
    "goal distance falls",
    "action R2",
    "translation error",
    "translation cosine",
]


def fmt(column: str, value) -> str:
    if isinstance(value, str):
        return value
    if column == "clips":
        return str(value)
    if column == "goal distance falls":
        return f"{100 * value:.0f}%"
    if column in ("rho", "action R2", "translation cosine", "translation error"):
        return f"{value:.2f}"
    return f"{value:.1f}"


def table(rows: list[dict], columns: list[str] = COLUMNS) -> str:
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join("---" for _ in columns) + "|"]
    lines += ["| " + " | ".join(fmt(c, r[c]) for c in columns) + " |" for r in rows]
    return "\n".join(lines) + "\n"


# Is a readout linear in the actions within one clip? Leave-one-out fits per clip, against a global fit, with the
# four actions of a chunk summed into one (7 numbers per step, so that a clip of 8 to 12 steps can be fitted).


def step_actions(chunks: np.ndarray) -> np.ndarray:
    """Chunked actions [K, 28] -> one action per latent step [K, 7], the sum of the chunk's 4 actions."""
    return np.asarray(chunks, np.float64).reshape(len(chunks), TEMPORAL_STRIDE, ACTION_DIM).sum(1)


def _ridge_solve(g: np.ndarray, c: np.ndarray, alpha: float) -> np.ndarray:
    """W^T [k, d] from the normal equations g = a^T a, c = a^T y, with a ridge of `alpha` times the mean diagonal."""
    k = len(g)
    return np.linalg.solve(g + alpha * np.trace(g) / k * np.eye(k), c)


def _fit_score(ds: np.ndarray, pred: np.ndarray) -> tuple[float, float]:
    """(R^2 against the clip's mean step, mean cosine between predicted and real steps)."""
    res = ((ds - pred) ** 2).sum()
    var = ((ds - ds.mean(0)) ** 2).sum()
    cos = (ds * pred).sum(1) / np.maximum(np.linalg.norm(ds, axis=1) * np.linalg.norm(pred, axis=1), 1e-30)
    return float(1.0 - res / max(var, 1e-30)), float(cos.mean())


def loo_linear(s: np.ndarray, actions: np.ndarray, alpha: float = 1e-2) -> tuple[float, float]:
    """Leave-one-step-out linear fit of the steps of one clip, s [T, d] and step actions [T - 1, k]: every step is
    predicted by W fitted on the clip's other steps. Returns (R^2, mean cosine)."""
    ds = np.diff(np.asarray(s, np.float64), axis=0)
    a = np.asarray(actions, np.float64)
    g, c = a.T @ a, a.T @ ds
    pred = np.empty_like(ds)
    for k in range(len(ds)):
        pred[k] = a[k] @ _ridge_solve(g - np.outer(a[k], a[k]), c - np.outer(a[k], ds[k]), alpha)
    return _fit_score(ds, pred)


def loco_linear(states: list[np.ndarray], actions: list[np.ndarray], alpha: float = 1e-2) -> list[tuple[float, float]]:
    """Leave-one-clip-out global linear fit: every clip's steps are predicted by one W fitted on all other clips.
    Returns (R^2, mean cosine) per clip, scored like `loo_linear`."""
    parts = []
    g, c = None, None
    for s, a in zip(states, actions):
        ds = np.diff(np.asarray(s, np.float64), axis=0)
        a = np.asarray(a, np.float64)
        gi, ci = a.T @ a, a.T @ ds
        parts.append((ds, a, gi, ci))
        g = gi if g is None else g + gi
        c = ci if c is None else c + ci
    out = []
    for ds, a, gi, ci in parts:
        out.append(_fit_score(ds, a @ _ridge_solve(g - gi, c - ci, alpha)))
    return out


LOCAL_COLUMNS = [
    "set",
    "readout",
    "fit",
    "clips",
    "steps per clip",
    "median R2",
    "mean R2",
    "clips with R2 > 0.5",
    "cosine",
]


def local_rows(
    set_name: str, readout: Readout, clips: list[Clip], min_steps: int = 8, alpha: float = 1e-2
) -> list[dict]:
    """Two rows for a readout on the clips with at least `min_steps` steps: the per-clip leave-one-step-out fit and
    the global leave-one-clip-out fit, both on the chunk-summed actions."""
    use = [c for c in clips if c.frames - 1 >= min_steps]
    if not use:
        return []
    states = [readout.states(c) for c in use]
    actions = [step_actions(c.actions) for c in use]
    per_clip = [loo_linear(s, a, alpha) for s, a in zip(states, actions)]
    rows = []
    for fit, scores in (
        ("per clip, leave one step out", per_clip),
        ("global, leave one clip out", loco_linear(states, actions, alpha)),
    ):
        r2 = np.array([r for r, _ in scores])
        rows.append(
            {
                "set": set_name,
                "readout": readout.name,
                "fit": fit,
                "clips": len(use),
                "steps per clip": float(np.mean([c.frames - 1 for c in use])),
                "median R2": float(np.median(r2)),
                "mean R2": float(r2.mean()),
                "clips with R2 > 0.5": float((r2 > 0.5).mean()),
                "cosine": float(np.mean([k for _, k in scores])),
            }
        )
    return rows


def fmt_local(column: str, value) -> str:
    if isinstance(value, str):
        return value
    if column == "clips":
        return str(value)
    if column == "clips with R2 > 0.5":
        return f"{100 * value:.0f}%"
    if column == "steps per clip":
        return f"{value:.1f}"
    return f"{value:.2f}"


def local_table(rows: list[dict]) -> str:
    lines = ["| " + " | ".join(LOCAL_COLUMNS) + " |", "|" + "|".join("---" for _ in LOCAL_COLUMNS) + "|"]
    lines += ["| " + " | ".join(fmt_local(c, r[c]) for c in LOCAL_COLUMNS) + " |" for r in rows]
    return "\n".join(lines) + "\n"
