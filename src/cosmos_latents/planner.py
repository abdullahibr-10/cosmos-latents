"""A sampling planner (cross-entropy method) over action sequences, with a world model that imagines each sequence
and a cost read from the imagined frames. Nothing here touches Cosmos; `scripts/plan_test.py` plugs it in.

The planner is deliberately plain: K sequences drawn per round from a Gaussian per step and action dimension, the
top quarter refit the mean and the standard deviation, `rounds` rounds, the best sequence ever scored is kept. The
gripper dimension is not planned: it stays at the value of the start frame (a state, not a step). Costs are what a
latent planner uses: the mean distance of the imagined frames to the goal in the readout (path cost, the better of
the two in the Fraunhofer JEPA paper) and the distance of the last imagined frame (terminal cost).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

import numpy as np

GRIPPER = 6  # index of the gripper state in NVIDIA's 7-dimensional actions


@dataclasses.dataclass
class Scored:
    actions: np.ndarray  # [T, 7]
    path_cost: float
    end_cost: float
    s: np.ndarray  # the readout of the imagined frames, [frames, dim]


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


@dataclasses.dataclass
class CEMResult:
    best: Scored
    rounds: list[list[Scored]]  # every candidate scored, round by round

    @property
    def evaluations(self) -> int:
        return sum(len(r) for r in self.rounds)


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
) -> CEMResult:
    """Plan `steps` actions: round 1 draws `samples` sequences from N(0, std) per step (std [7], gripper fixed),
    later rounds from the mean and the standard deviation of the elites of the round before (std not below
    `std_floor` times the initial std). The sequence with the lowest `cost` ("path" or "end") over all rounds wins."""
    rng = np.random.default_rng(seed)
    std = np.asarray(std, np.float64)
    mean = np.zeros((steps, len(std)))
    sd = np.tile(std, (steps, 1))
    floor = std_floor * np.tile(std, (steps, 1))
    n_elite = max(2, int(round(elite_share * samples)))
    key = (lambda c: c.path_cost) if cost == "path" else (lambda c: c.end_cost)
    history, best = [], None
    for _ in range(rounds):
        scored = []
        for _k in range(samples):
            a = mean + sd * rng.normal(size=mean.shape)
            a[:, GRIPPER] = gripper
            scored.append(score(imagine, a, s_goal))
        history.append(scored)
        ranked = sorted(scored, key=key)
        if best is None or key(ranked[0]) < key(best):
            best = ranked[0]
        elites = np.stack([c.actions for c in ranked[:n_elite]]).astype(np.float64)
        mean = elites.mean(0)
        sd = np.maximum(elites.std(0), floor)
    return CEMResult(best, history)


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
