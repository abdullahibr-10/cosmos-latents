"""Paired comparison of two runs of scripts/plan_hidden.py on the same clips (CPU, seconds): a treated model (for
example straightB) against its control (the baseline), per planner and measure.

For every clip present in both runs, the difference treated - control of each measure. Per pair, planner and measure:
the two means, the mean difference with a 95% paired bootstrap interval over clips (10,000 draws), the share of clips
where the treated model is better, and the two-sided sign test over the clips that differ. A difference whose
interval excludes 0 holds over these clips.

Each side can be several runs joined by commas (FOLDER,FOLDER=FOLDER,FOLDER): per clip, the mean over the runs that
have it. Runs of the same clips with other planner seeds are so averaged per clip, and runs of other clips add clips.

    python scripts/plan_compare.py --base $RESULTS_DIR/bridge/plan_hidden \\
        --pairs 2b_bridge_256_straightB_020000=2b_bridge_256_jupiter_020000 kl_B_05_008000=kl_control_008000 \\
        --out $RESULTS_DIR/bridge/plan_hidden/compare.md
"""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np
from scipy.stats import binomtest

MEASURES = {  # name in the clip files, label, whether larger is better
    "progress": ("progress", True),
    "cosine": ("translation cosine", True),
    "psnr": ("psnr end", True),
}


def load_run(folder: str) -> dict[str, dict[str, float]]:
    """{clip: {key: value}} of the per-clip files of a run (scalars only)."""
    out = {}
    for f in sorted(glob.glob(os.path.join(folder, "*.npz"))):
        with np.load(f) as x:
            out[os.path.splitext(os.path.basename(f))[0]] = {
                k: float(x[k]) for k in x.files if x[k].ndim == 0 and x[k].dtype.kind in "fiu"
            }
    if not out:
        raise FileNotFoundError(f"no clip files in {folder}")
    return out


def load_runs(folders: list[str]) -> dict[str, dict[str, float]]:
    """{clip: {key: mean over the runs that have the clip and the key}} of several runs."""
    values: dict[str, dict[str, list[float]]] = {}
    for folder in folders:
        for clip, rec in load_run(folder).items():
            for k, v in rec.items():
                values.setdefault(clip, {}).setdefault(k, []).append(v)
    return {clip: {k: float(np.mean(v)) for k, v in rec.items()} for clip, rec in values.items()}


def paired(diff: np.ndarray, draws: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """(mean, low, high) of the mean difference with a 95% bootstrap interval over the clips."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(draws, len(diff)))
    lo, hi = np.percentile(diff[idx].mean(1), [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)


def sign_test(diff: np.ndarray, larger_better: bool) -> tuple[float, float]:
    """(share of clips where the treated model is better, two-sided sign-test p over the clips that differ)."""
    better = (diff > 0) if larger_better else (diff < 0)
    worse = (diff < 0) if larger_better else (diff > 0)
    n = int(better.sum() + worse.sum())
    p = binomtest(int(better.sum()), n, 0.5).pvalue if n else float("nan")
    return float(better.mean()), float(p)


def compare(treated: dict, control: dict, planners: list[str]) -> list[dict]:
    clips = sorted(set(treated) & set(control))
    rows = []
    for planner in planners:
        for key, (label, larger_better) in MEASURES.items():
            name = f"{key}_{planner}"
            use = [c for c in clips if name in treated[c] and name in control[c]]
            use = [c for c in use if np.isfinite(treated[c][name]) and np.isfinite(control[c][name])]
            if len(use) < 3:
                continue
            t = np.array([treated[c][name] for c in use])
            k = np.array([control[c][name] for c in use])
            mean, lo, hi = paired(t - k)
            share, p = sign_test(t - k, larger_better)
            rows.append(
                dict(
                    planner=planner,
                    measure=label,
                    clips=len(use),
                    control=float(k.mean()),
                    treated=float(t.mean()),
                    diff=mean,
                    lo=lo,
                    hi=hi,
                    share=share,
                    p=p,
                    holds=bool(lo > 0 or hi < 0),
                )
            )
    return rows


def table(pair: str, rows: list[dict]) -> str:
    lines = [
        f"## {pair}",
        "",
        "| planner | measure | clips | control | treated | difference | 95% interval | treated better | sign test p |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['planner']} | {r['measure']} | {r['clips']} | {r['control']:.3f} | {r['treated']:.3f} | "
            f"{r['diff']:+.3f}{' *' if r['holds'] else ''} | [{r['lo']:+.3f}, {r['hi']:+.3f}] | "
            f"{100 * r['share']:.0f}% | {r['p']:.3g} |"
        )
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="the folder that holds the runs")
    ap.add_argument("--pairs", nargs="+", required=True, help="TREATED=CONTROL run folder names")
    ap.add_argument("--planners", nargs="+", default=["cem", "gd"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    parts = [
        "# Paired comparison of planning runs",
        "",
        "Written by `scripts/plan_compare.py`. Per clip, treated minus control; the mean difference with a 95% "
        "paired bootstrap interval over clips (* when it excludes 0), the share of clips where the treated model is "
        "better, and the two-sided sign test over the clips that differ.",
        "",
    ]
    for pair in args.pairs:
        treated, _, control = pair.partition("=")
        if not control:
            raise SystemExit(f"{pair}: give TREATED=CONTROL")
        rows = compare(
            load_runs([os.path.join(args.base, f) for f in treated.split(",")]),
            load_runs([os.path.join(args.base, f) for f in control.split(",")]),
            args.planners,
        )
        parts.append(table(f"{treated} against {control}", rows))
    text = "\n".join(parts)
    print(text)
    with open(args.out, "w") as fh:
        fh.write(text)
    print(args.out)


if __name__ == "__main__":
    main()
