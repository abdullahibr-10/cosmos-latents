"""Why does the planner stop short of the demonstration? Two checks on data that exists (CPU, seconds).

1. --plans: per clip of a scripts/plan_test.py run, compare the planner's own cost of its best sequence with the
   cost of the demonstration's actions (the cost the planner minimised: path, end or both, from the run's settings).
       search short   the planner's best still costs more than the demonstration: the search did not find it
       cost fooled    the planner's best costs no more than the demonstration, but its imagined end frame is further
                      from the real end frame (PSNR lower by --margin dB): the cost accepted a wrong frame
   With the overshoot (length ratio) of each group. A run that is mostly "cost fooled" is limited by the readout, a
   run that is mostly "search short" by the planner.
2. --head: along the held-out real clips of the head's training run (13 latent frames), take the middle frame as the
   goal and compare the readout's distance to it with the end effector's, separately for the frames before the goal
   (approach) and after it (the hand has moved on): the Spearman agreement of both sides and the ratio of the
   readout's distance per unit of end-effector distance after against before. A ratio well below 1 means the
   readout's distance flattens once the hand has passed the goal, which is what lets a planner overshoot.

    python scripts/plan_diagnose.py --plans released=$RESULTS_DIR/bridge/plantest_velocity/released --out .../d.md
    python scripts/plan_diagnose.py --head $RESULTS_DIR/bridge/planhead/vae --out .../diagnose.md
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

from cosmos_latents.planhead import PlanHead, head_states

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plan_head import load_folder, split  # noqa: E402

PLAN_COLUMNS = [
    "run",
    "clips",
    "search short",
    "cost fooled",
    "planner found better",
    "overshoot when fooled",
    "overshoot when short",
]
GOAL_COLUMNS = ["set", "clips", "rho before", "rho after", "slope after / before", "clips with ratio < 0.5"]


def plan_rows(label: str, folder: str, margin: float) -> dict:
    with open(os.path.join(folder, "summary.json")) as fh:
        cost = json.load(fh)["settings"].get("cost", "path")
    short, fooled, better, ratio_f, ratio_s = 0, 0, 0, [], []
    n = 0
    for f in sorted(glob.glob(os.path.join(folder, "*.npz"))):
        with np.load(f) as x:
            if "cost_planned" not in x.files:
                continue
            n += 1

            def own(key):
                path, end = float(x[f"cost_{key}"]), float(x[f"end_cost_{key}"])
                return {"path": path, "end": end, "both": 0.5 * (path + end)}[cost]

            planned, real = own("planned"), own("real")
            ratio = float(x["length_ratio"])
            if planned > real:
                short += 1
                ratio_s.append(ratio)
            elif float(x["psnr_planned"]) < float(x["psnr_real"]) - margin:
                fooled += 1
                ratio_f.append(ratio)
            else:
                better += 1
    if n == 0:
        raise FileNotFoundError(f"no plan_test.py clips in {folder}")
    return {
        "run": label,
        "clips": n,
        "search short": short / n,
        "cost fooled": fooled / n,
        "planner found better": better / n,
        "overshoot when fooled": float(np.nanmedian(ratio_f)) if ratio_f else float("nan"),
        "overshoot when short": float(np.nanmedian(ratio_s)) if ratio_s else float("nan"),
    }


def goal_rows(head_dir: str, min_frames: int = 9) -> list[dict]:
    from scipy.stats import spearmanr

    saved = torch.load(os.path.join(head_dir, "head.pt"), map_location="cpu", weights_only=False)
    cfg = saved["config"]
    held = set()
    for item in cfg["eval"]:
        folder = item.split("=", 1)[1] if "=" in item else item
        held |= {c.name for c in load_folder(folder, cfg["actions"])}
    pool = []
    for folder in cfg["train"]:
        pool += [c for c in load_folder(folder, cfg["actions"]) if c.name not in held]
    train, val = split(pool, cfg["holdout"], cfg["seed"])
    head = PlanHead(train[0].tokens.shape[-1], tuple(saved["grid"]), dim=cfg["dim"], width=cfg["width"])
    head.load_state_dict(saved["state_dict"])
    head.eval()
    rows = []
    for set_name, clips in (("held-out real", val), ("train", train)):
        before, after, ratios = [], [], []
        for c in clips:
            if c.frames < min_frames:
                continue
            s = head_states(head, c, "cpu")
            g = c.frames // 2
            ds = np.linalg.norm(s - s[g], axis=1)
            dp = np.linalg.norm(c.pos - c.pos[g], axis=1)
            b, a = slice(0, g), slice(g + 1, c.frames)
            if dp[b].max() < 1e-9 or dp[a].max() < 1e-9:
                continue
            before.append(spearmanr(ds[b], dp[b]).correlation)
            after.append(spearmanr(ds[a], dp[a]).correlation)
            slope_b = (ds[b] * dp[b]).sum() / (dp[b] ** 2).sum()
            slope_a = (ds[a] * dp[a]).sum() / (dp[a] ** 2).sum()
            ratios.append(slope_a / max(slope_b, 1e-12))
        ratios = np.array(ratios)
        rows.append(
            {
                "set": set_name,
                "clips": len(ratios),
                "rho before": float(np.nanmean(before)) if before else float("nan"),
                "rho after": float(np.nanmean(after)) if after else float("nan"),
                "slope after / before": float(np.median(ratios)) if len(ratios) else float("nan"),
                "clips with ratio < 0.5": float((ratios < 0.5).mean()) if len(ratios) else float("nan"),
            }
        )
    return rows


def fmt(column: str, value) -> str:
    if isinstance(value, str):
        return value
    if column == "clips":
        return str(value)
    if column in ("search short", "cost fooled", "planner found better", "clips with ratio < 0.5"):
        return f"{100 * value:.0f}%"
    return f"{value:.2f}"


def table(rows: list[dict], columns: list[str]) -> str:
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join("---" for _ in columns) + "|"]
    lines += ["| " + " | ".join(fmt(c, r[c]) for c in columns) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plans", nargs="*", default=[], help="LABEL=FOLDER of plan_test.py runs (one model each)")
    ap.add_argument("--head", default=None, help="output folder of plan_head.py, for the goal check")
    ap.add_argument("--margin", type=float, default=2.0, help="dB below the demonstration's PSNR that counts as fooled")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    text = "# Why the planner stops short\n\nWritten by `scripts/plan_diagnose.py`.\n"
    if args.plans:
        rows = []
        for item in args.plans:
            label, folder = item.split("=", 1) if "=" in item else (os.path.basename(os.path.normpath(item)), item)
            rows.append(plan_rows(label, folder, args.margin))
        text += (
            "\n## Per clip: search or cost\n\nsearch short: the planner's best sequence costs more than the "
            "demonstration's actions in the planner's own cost. cost fooled: it costs no more, but its imagined end "
            f"frame is more than {args.margin:g} dB further from the real end frame. planner found better: it costs "
            "no more and the frame is as close. overshoot: median length ratio of the planned translation to the "
            "real one in that group.\n\n" + table(rows, PLAN_COLUMNS)
        )
    if args.head:
        rows = goal_rows(args.head)
        text += (
            "\n## Along real clips: does the readout's distance flatten past the goal?\n\nThe middle latent frame of "
            "each clip is the goal. rho: Spearman agreement between the readout's distance to the goal and the end "
            "effector's, over the frames before the goal and over the frames after it. slope: the readout's distance "
            "per unit of end-effector distance, after the goal relative to before (1 = symmetric; below 1 = the "
            "readout flattens once the hand has passed the goal).\n\n" + table(rows, GOAL_COLUMNS)
        )
    print(text)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        fh.write(text)
    print(args.out)


if __name__ == "__main__":
    main()
