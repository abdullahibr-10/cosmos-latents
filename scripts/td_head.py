"""Train the temporal-distance head (`cosmos_latents.tdcost`) on the block features of td_features.py (one GPU,
minutes): 90% of the clips for training, 10% held out, and on the held-out clips the agreement of the head's distance
with the steps to the goal, its error in steps, and how far it keeps other clips' goals. Writes head.pt, results.json
and results.md next to the features folder.

--n-train N trains on only the first N training clips (the held-out clips stay the same, so heads trained on
different N are judged on the same clips), with the epochs raised so that the number of updates stays that of the
full set: how much data the head needs.

    python scripts/td_head.py --features $RESULTS_DIR/bridge/td/<run>/features --out $RESULTS_DIR/bridge/td/<run>
"""

from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import logging
import os

import numpy as np
import torch

from cosmos_latents.tdcost import TDHead, evaluate_td, fit_td, save_head

log = logging.getLogger("td_head")


def load_features(folder: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    files = sorted(glob.glob(os.path.join(folder, "*.npz")))
    if not files:
        raise FileNotFoundError(f"no features in {folder}")
    states, goals, names, gi = [], [], [], None
    for f in files:
        with np.load(f) as x:
            states.append(x["states"])
            goals.append(x["goals"])
            gi = x["goal_index"]
        names.append(os.path.splitext(os.path.basename(f))[0])
    return np.stack(states), np.stack(goals), np.asarray(gi), names


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--holdout", type=float, default=0.1)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--n-asym", type=int, default=32)
    ap.add_argument("--margin", type=float, default=4.0)
    ap.add_argument("--epochs", type=int, default=30, help="epochs over the full training set")
    ap.add_argument("--n-train", type=int, default=0, help="train on the first N training clips only (0: all)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    torch.manual_seed(args.seed)
    states, goals, gi, names = load_features(args.features)
    order = np.random.default_rng(args.seed).permutation(len(states))
    n_val = int(round(args.holdout * len(states)))
    val, train = order[:n_val], order[n_val:]
    epochs = args.epochs
    if args.n_train:
        if not 0 < args.n_train <= len(train):
            raise SystemExit(f"--n-train {args.n_train}: there are {len(train)} training clips")
        epochs = -(-args.epochs * len(train) // args.n_train)  # the same number of updates as on the full set
        train = train[: args.n_train]
    log.info("%d training and %d held-out clips, features %s", len(train), len(val), states.shape[2:])
    head = TDHead(states.shape[-1], (8, 10), dim=args.dim, width=args.width, n_asym=args.n_asym).to(args.device)
    before = evaluate_td(head, states[val], goals[val], gi, args.margin)
    logs = fit_td(
        head,
        (states[train], goals[train]),
        (states[val], goals[val]),
        gi,
        margin=args.margin,
        epochs=epochs,
        batch_size=args.batch,
        lr=args.lr,
        seed=args.seed,
        device=args.device,
        log=log.info,
    )
    after = evaluate_td(head, states[val], goals[val], gi, args.margin)
    os.makedirs(args.out, exist_ok=True)
    settings = {**vars(args), "epochs run": epochs, "training clips": len(train)}
    save_head(head, os.path.join(args.out, "head.pt"), {"settings": settings, "held_out": [names[i] for i in val]})
    with open(os.path.join(args.out, "results.json"), "w") as fh:
        json.dump(
            {"settings": settings, "before": before, "after": after, "epochs": [dataclasses.asdict(x) for x in logs]},
            fh,
            indent=1,
        )
    lines = [
        "# Temporal-distance head",
        "",
        f"Written by `scripts/td_head.py` from `{args.features}`: {len(train)} training and {len(val)} held-out clips, "
        f"margin {args.margin}, {epochs} epochs. On the held-out clips: rho steps, the Spearman agreement of the "
        "head's distance with the latent steps to the goal; error steps, the mean absolute error in steps; "
        "cross apart, the share of other clips' goals at least the margin away.",
        "",
        "| | rho steps | error steps | cross apart | cross distance |",
        "|---|---|---|---|---|",
    ]
    for label, r in (("untrained", before), ("trained", after)):
        lines.append(
            f"| {label} | {r['rho steps']:.2f} | {r['error steps']:.2f} | {100 * r['cross apart']:.0f}% | "
            f"{r['cross distance']:.2f} |"
        )
    text = "\n".join(lines) + "\n"
    with open(os.path.join(args.out, "results.md"), "w") as fh:
        fh.write(text)
    print(text)


if __name__ == "__main__":
    main()
