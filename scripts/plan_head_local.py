"""Is the planning readout linear in the actions within one clip? (CPU, seconds)

scripts/plan_head.py found no single W with s_k - s_{k-1} ~ W A_k across clips. This check asks whether such a W
exists per clip: for every held-out real clip with at least --min-steps steps, each step is predicted by a W fitted
on the clip's other steps (leave one step out), against the global fit where the clip's steps are predicted by a W
fitted on all other clips (leave one clip out). Both use the four actions of a chunk summed into one (7 numbers per
step), so that a clip of 8 to 12 steps can be fitted. Rows for the three readouts of plan_head.py: the end effector
itself (the ceiling; exactly linear in world-frame actions), the raw latent and the trained head. A high per-clip
R^2 next to a low global one means the action effect is fixed within a scene and differs between scenes.

    python scripts/plan_head_local.py --head $RESULTS_DIR/bridge/planhead/vae   # -> <head folder>/local.md
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

import numpy as np
import torch

from cosmos_latents.planhead import PlanHead, Readout, fit_linear, head_states, local_rows, local_table

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plan_head import load_folder, split  # noqa: E402

log = logging.getLogger("plan_head_local")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--head", required=True, help="output folder of plan_head.py (head.pt, results.json)")
    ap.add_argument("--sets", nargs="+", default=["held-out real"], choices=["held-out real", "train"])
    ap.add_argument("--min-steps", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=1e-2, help="ridge, relative to the mean diagonal")
    ap.add_argument("--out", default=None, help="Markdown file (default: <head folder>/local.md)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    saved = torch.load(os.path.join(args.head, "head.pt"), map_location="cpu", weights_only=False)
    cfg = saved["config"]
    log.info(
        "head trained with: actions %s, dim %d, width %d, seed %d",
        cfg["actions"],
        cfg["dim"],
        cfg["width"],
        cfg["seed"],
    )

    held_names = set()
    for item in cfg["eval"]:
        folder = item.split("=", 1)[1] if "=" in item else item
        held_names |= {c.name for c in load_folder(folder, cfg["actions"])}
    pool = []
    for folder in cfg["train"]:
        pool += [c for c in load_folder(folder, cfg["actions"]) if c.name not in held_names]
    train, val = split(pool, cfg["holdout"], cfg["seed"])  # the same split as the training run
    log.info("%d training clips, %d held out, as in the training run", len(train), len(val))
    sets = {"train": train, "held-out real": val}

    head = PlanHead(train[0].tokens.shape[-1], tuple(saved["grid"]), dim=cfg["dim"], width=cfg["width"])
    head.load_state_dict(saved["state_dict"])
    head.eval()
    W_pos = fit_linear([c.pos for c in train], [c.actions for c in train])
    W_raw = fit_linear([c.raw for c in train], [c.actions for c in train])
    readouts = [
        Readout("end effector", lambda c: c.pos, W_pos),
        Readout("raw latent", lambda c: c.raw.astype(np.float64), W_raw),
        Readout("head", lambda c: head_states(head, c, "cpu"), head.W.detach().numpy().astype(np.float64)),
    ]
    rows = []
    for set_name in args.sets:
        for r in readouts:
            rows += local_rows(set_name, r, sets[set_name], args.min_steps, args.alpha)
    text = local_table(rows)
    print(text)
    out = args.out or os.path.join(args.head, "local.md")
    with open(out, "w") as fh:
        fh.write(
            "# Is the readout linear in the actions within one clip?\n\nWritten by `scripts/plan_head_local.py` for "
            f"the head in `{args.head}` (actions: {cfg['actions']}); clips with at least {args.min_steps} steps. "
            "per clip: every step predicted by a W fitted on the clip's other steps. global: every clip predicted by "
            "a W fitted on all other clips. Both on the chunk-summed actions (7 per step). R2 is against the clip's "
            "mean step; cosine is the mean direction agreement between predicted and real steps.\n\n" + text
        )
    print(out)


if __name__ == "__main__":
    main()
