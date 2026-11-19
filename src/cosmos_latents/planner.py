"""A sampling planner (cross-entropy method) over action sequences, with a world model that imagines each sequence
and a cost read from the imagined frames. Nothing here touches Cosmos; `scripts/plan_test.py` plugs it in.

The planner is deliberately plain: K sequences drawn per round from a Gaussian, the top quarter refit the mean and
the standard deviation, `rounds` rounds, the best sequence ever scored is kept. Two kinds of proposals:
    steps      every step drawn on its own (12 x 6 numbers); sequences zigzag, as 12 independent draws do
    velocity   one velocity per segment of the sequence (`segments`, default 1), repeated over its steps, plus a
               small per-step noise; the search runs over the segment velocities (6 x segments numbers). Bridge
               demonstrations are close to constant velocity over 12 steps, so this is where the good sequences are.
The gripper dimension is not planned: it stays at the value of the start frame (a state, not a step). Costs are what
a latent planner uses: the mean distance of the imagined frames to the goal in the readout (path cost, the better of
the two in the Fraunhofer JEPA paper) and the distance of the last imagined frame (terminal cost).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

import numpy as np

GRIPPER = 6  # index of the gripper state in NVIDIA's 7-dimensional actions


PROPOSALS = ("steps", "velocity")


@dataclasses.dataclass
class Scored:
    actions: np.ndarray  # [T, 7]
    path_cost: float
    end_cost: float
    s: np.ndarray  # the readout of the imagined frames, [frames, dim]
    params: np.ndarray | None = None  # what the search drew for this sequence (the segment velocities), if any


def costs(s: np.ndarray, s_goal: np.ndarray, first: int = 1) -> tuple[float, float]:
    """(path cost, terminal cost) of a readout path s [frames, dim] against the goal: the mean distance of frames
    `first` onwards (frame 0 is the conditioning frame, the same for every sequence) and the distance of the last."""
    d = np.linalg.norm(s[first:].astype(np.float64) - s_goal.astype(np.float64), axis=1)
    return float(d.mean()), float(d[-1])


def score(imagine: Callable[[np.ndarray], np.ndarray], actions: np.ndarray, s_goal: np.ndarray) -> Scored:
    """`imagine(actions)` returns the readout [frames, dim] of the imagined clip."""
    s = np.asarray(imagine(actions), np.float64)
    path, end = costs(s, s_goal)
    return Scored(np.asarray(actions, np.float32), path, end, s)


def score_many(
    imagine_many: Callable[[list[np.ndarray]], list[np.ndarray]], actions: list[np.ndarray], s_goal: np.ndarray
) -> list[Scored]:
    """`imagine_many(sequences)` returns one readout per sequence; the world model imagines them together."""
    readouts = imagine_many(actions)
    assert len(readouts) == len(actions), f"{len(readouts)} readouts for {len(actions)} sequences"
    out = []
    for a, s in zip(actions, readouts):
        s = np.asarray(s, np.float64)
        path, end = costs(s, s_goal)
        out.append(Scored(np.asarray(a, np.float32), path, end, s))
    return out


@dataclasses.dataclass
class CEMResult:
    best: Scored
    rounds: list[list[Scored]]  # every candidate scored, round by round
    polish: Scored | None = None  # the best sequence's velocities without their per-step noise, when scored

    @property
    def evaluations(self) -> int:
        return sum(len(r) for r in self.rounds) + (self.polish is not None)


def segment_of_step(steps: int, segments: int) -> np.ndarray:
    """Which segment each of `steps` steps belongs to, segments of (nearly) equal length."""
    return (np.arange(steps) * segments) // steps


def expand_velocity(params: np.ndarray, steps: int, noise: np.ndarray, gripper: float) -> np.ndarray:
    """Segment velocities [segments, 7] -> actions [steps, 7]: each step takes its segment's velocity plus `noise`
    [steps, 7] (zero for a noiseless expansion); the gripper is set to `gripper`."""
    a = np.asarray(params, np.float64)[segment_of_step(steps, len(params))] + noise
    a[:, GRIPPER] = gripper
    return a


def sequence_params(actions: np.ndarray, proposal: str, segments: int = 1) -> np.ndarray:
    """The search parameters that stand for a given action sequence [steps, 7]: the sequence itself for "steps", its
    mean velocity per segment [segments, 7] for "velocity" (the `init_mean` of `cem` that starts the search at a
    demonstration)."""
    a = np.asarray(actions, np.float64)
    if proposal == "steps":
        return a.copy()
    seg = segment_of_step(len(a), segments)
    return np.stack([a[seg == k].mean(0) for k in range(segments)])


def cem(
    imagine: Callable[[np.ndarray], np.ndarray],
    s_goal: np.ndarray,
    steps: int,
    std: np.ndarray,
    gripper: float,
    samples: int = 16,
    rounds: int = 2,
    elite_share: float = 0.25,
    std_floor: float = 0.1,
    seed: int = 0,
    cost: str = "path",
    proposal: str = "steps",
    segments: int = 1,
    noise: float = 0.3,
    init_mean: np.ndarray | None = None,
    init_std: float = 1.0,
    polish: bool = False,
    imagine_many: Callable[[list[np.ndarray]], list[np.ndarray]] | None = None,
) -> CEMResult:
    """Plan `steps` actions. Round 1 draws `samples` sequences from N(init_mean, init_std * std) (std [7] per action
    dimension, the gripper fixed; by default the mean is 0 and init_std 1, the prior), later rounds from the mean and
    the standard deviation of the elites of the round before (not below `std_floor` times the initial std). With
    proposal "steps" the search runs over every step; with "velocity" over `segments` velocities per sequence, each
    repeated over its steps with per-step noise of `noise` times std. `init_mean` has the search's shape ([steps, 7]
    or [segments, 7]): a demonstration's own parameters there make the search start where the answer is known to be,
    which tells what the cost makes of it; the start itself, without per-step noise, is then the first sequence
    scored. The sequence with the lowest `cost` over all rounds wins: "path" (mean distance of the imagined frames to
    the goal, which also rewards getting there early), "end" (the last frame only) or "both" (their mean). With
    `polish`, velocity proposals score the winner's velocities once more without their per-step noise at the end and
    keep that if it is better (one more evaluation; the noise is for the search, not for the answer). With
    `imagine_many`, a round's sequences are imagined together (one call with the list of them), which is how a world
    model that can take a batch is kept busy; `imagine` then serves the single sequences only."""
    if proposal not in PROPOSALS:
        raise ValueError(f"proposal must be one of {PROPOSALS}, got {proposal!r}")
    rng = np.random.default_rng(seed)
    std = np.asarray(std, np.float64)
    rows = steps if proposal == "steps" else segments
    if init_mean is None:
        mean = np.zeros((rows, len(std)))
    else:
        mean = np.array(init_mean, np.float64)
        if mean.shape != (rows, len(std)):
            raise ValueError(f"init_mean must have shape {(rows, len(std))}, got {mean.shape}")
    sd = init_std * np.tile(std, (rows, 1))
    floor = std_floor * np.tile(std, (rows, 1))
    n_elite = max(2, int(round(elite_share * samples)))
    key = {
        "path": lambda c: c.path_cost,
        "end": lambda c: c.end_cost,
        "both": lambda c: 0.5 * (c.path_cost + c.end_cost),
    }[cost]
    history, best = [], None
    for r in range(rounds):
        drawn, sequences = [], []
        for k in range(samples):
            start = r == 0 and k == 0 and init_mean is not None  # the given start, scored as it is
            params = mean.copy() if start else mean + sd * rng.normal(size=mean.shape)
            if proposal == "steps":
                a = params.copy()
                a[:, GRIPPER] = gripper
            else:
                jitter = 0.0 if start else noise * std * rng.normal(size=(steps, len(std)))
                a = expand_velocity(params, steps, jitter, gripper)
            drawn.append(params)
            sequences.append(a)
        if imagine_many is None:
            scored = [score(imagine, a, s_goal) for a in sequences]
        else:
            scored = score_many(imagine_many, sequences, s_goal)
        for sc, params in zip(scored, drawn):
            sc.params = params
        history.append(scored)
        ranked = sorted(scored, key=key)
        if best is None or key(ranked[0]) < key(best):
            best = ranked[0]
        elites = np.stack([c.params for c in ranked[:n_elite]]).astype(np.float64)
        mean = elites.mean(0)
        sd = np.maximum(elites.std(0), floor)
    polished = None
    if polish and proposal == "velocity" and noise > 0:
        polished = score(imagine, expand_velocity(best.params, steps, 0.0, gripper), s_goal)
        polished.params = best.params
        if key(polished) < key(best):
            best = polished
    return CEMResult(best, history, polished)


def action_std(actions: list[np.ndarray]) -> np.ndarray:
    """Standard deviation per action dimension over all steps of the given clips [T_i, 7]; the prior of round 1."""
    a = np.concatenate([np.asarray(x, np.float64) for x in actions])
    return a.std(0)


def translation_agreement(planned: np.ndarray, real: np.ndarray) -> tuple[float, float]:
    """(cosine, length ratio) of the total translation of two action sequences [T, 7]."""
    p, r = planned[:, :3].sum(0).astype(np.float64), real[:, :3].sum(0).astype(np.float64)
    nr, npl = np.linalg.norm(r), np.linalg.norm(p)
    if nr < 1e-9:
        return float("nan"), float("nan")
    return float(p @ r / max(npl * nr, 1e-30)), float(npl / nr)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """PSNR between two uint8 images or clips of the same shape, data range 255."""
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0**2 / mse))


SUMMARY_COLUMNS = [
    "run",
    "clips",
    "cost real",
    "cost planned",
    "cost still",
    "planned beats real",
    "progress real",
    "progress planned",
    "progress still",
    "translation cosine",
    "length ratio",
    "psnr real",
    "psnr planned",
    "psnr still",
]


def summarize(clips: list[dict]) -> dict:
    """Means over the per-clip records of scripts/plan_test.py."""

    def mean(key):
        v = np.array([c[key] for c in clips], np.float64)
        return float(np.nanmean(v)) if len(v) else float("nan")

    return {
        "clips": len(clips),
        "cost real": mean("cost_real"),
        "cost planned": mean("cost_planned"),
        "cost still": mean("cost_still"),
        "planned beats real": float(np.mean([c["cost_planned"] <= c["cost_real"] for c in clips]))
        if clips
        else float("nan"),
        "progress real": mean("progress_real"),
        "progress planned": mean("progress_planned"),
        "progress still": mean("progress_still"),
        "translation cosine": mean("translation_cosine"),
        "length ratio": mean("length_ratio"),
        "psnr real": mean("psnr_real"),
        "psnr planned": mean("psnr_planned"),
        "psnr still": mean("psnr_still"),
    }


def fmt(column: str, value) -> str:
    if isinstance(value, str):
        return value
    if column == "clips":
        return str(value)
    if column == "planned beats real":
        return f"{100 * value:.0f}%"
    if column.startswith("psnr"):
        return f"{value:.1f}"
    return f"{value:.2f}"


def table(rows: list[dict], columns: list[str] = SUMMARY_COLUMNS) -> str:
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join("---" for _ in columns) + "|"]
    lines += ["| " + " | ".join(fmt(c, r[c]) for c in columns) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def ood_penalty(actions, std, k: float = 2.0):
    """Per sequence, the mean over steps and the six planned dimensions of relu(|a| / std - k)^2: zero for moves
    within k standard deviations of the training moves, growing past them (the guard of PLDM, arXiv 2502.14819,
    against a planner that exploits moves the model never saw). numpy [B, T, 7] -> [B], or a torch tensor, with
    gradients."""
    if isinstance(actions, np.ndarray):
        z = np.abs(actions[..., :GRIPPER]) / np.maximum(np.asarray(std, np.float64)[:GRIPPER], 1e-12)
        return (np.maximum(z - k, 0.0) ** 2).mean(axis=(-1, -2))
    import torch

    s = torch.as_tensor(np.maximum(np.asarray(std, np.float64)[:GRIPPER], 1e-12), dtype=actions.dtype)
    z = actions[..., :GRIPPER].abs() / s.to(actions.device)
    return (torch.relu(z - k) ** 2).mean(dim=(-1, -2))


@dataclasses.dataclass
class GDResult:
    best: np.ndarray  # [T, 7]
    best_cost: float
    history: list[list[float]]  # the cost of every candidate at every iteration


def gd_plan(
    cost_fn: Callable,
    inits: np.ndarray,
    std: np.ndarray,
    gripper: float,
    iters: int = 20,
    lr: float = 0.1,
) -> GDResult:
    """Gradient-descent planning: K action sequences `inits` [K, T, 7] optimised together with Adam on their six
    planned dimensions, in units of the training moves' std (so one learning rate fits every dimension), the gripper
    held at `gripper`. `cost_fn(actions)` takes a torch tensor [K, T, 7] that requires gradients and returns the cost
    of each sequence [K]. The lowest cost seen at any iteration wins."""
    import torch

    s = torch.as_tensor(np.maximum(np.asarray(std, np.float64)[:GRIPPER], 1e-12), dtype=torch.float32)
    u = (torch.as_tensor(np.asarray(inits, np.float32)[..., :GRIPPER]) / s).clone().requires_grad_(True)
    opt = torch.optim.Adam([u], lr=lr)
    best, best_cost, history = None, float("inf"), []

    def actions_of(u_):
        g = torch.full((*u_.shape[:-1], 1), float(gripper), dtype=u_.dtype)
        return torch.cat([u_ * s, g], dim=-1)

    for it in range(iters + 1):
        a = actions_of(u)
        cost = cost_fn(a)
        values = cost.detach().cpu().double().numpy()
        history.append(values.tolist())
        k = int(values.argmin())
        if values[k] < best_cost:
            best_cost, best = float(values[k]), a[k].detach().cpu().numpy().astype(np.float32)
        if it == iters:
            break
        opt.zero_grad()
        cost.sum().backward()
        opt.step()
    return GDResult(best, best_cost, history)
