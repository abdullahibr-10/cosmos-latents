"""Which motions does the planner's cost see? Per axis of the gripper's motion (x, y, z, roll, pitch, yaw, gripper),
on real Bridge clips: how well the motion can be read from the VAE latent and from the readout of plan_head.py, and
how strongly each one's distance grows with it (CPU, minutes).

For every clip, the motion of latent frame t from frame 0 (positions and wrapped angles of the recorded state at the
latent frames, the gripper state) is set against the change of the representation from frame 0:

    R2         a ridge fit change -> motion on the head's training clips, scored per axis on its held-out clips
               (the raw latent is first reduced to its leading principal components of the training changes)
    distance   the squared distance between two frames of a clip fitted as a non-negative sum over the axes,
               sum_k w_k (motion_k / std_k)^2, over all frame pairs of the held-out clips; given as w_k / max w,
               so 1 is the axis the distance grows with most, 0 an axis it does not see

An axis the latent reads but the readout does not is blind in the readout (a readout question); one that neither
reads is blind in the latent itself (a model question).

    python scripts/plan_axes.py --head $RESULTS_DIR/bridge/planhead/vae --out $RESULTS_DIR/bridge/planhead/vae/axes.md
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

import numpy as np
import torch

from cosmos_latents.metrics import latent_states
from cosmos_latents.planhead import PlanHead, head_states

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plan_head import load_folder, split  # noqa: E402

log = logging.getLogger("plan_axes")
AXES = ("x", "y", "z", "roll", "pitch", "yaw", "gripper")


def motion_from_start(state: np.ndarray, gripper: np.ndarray) -> np.ndarray:
    """States at the latent frames [T, 6] and gripper [T] -> motion of frames 1.. from frame 0 [T - 1, 7], angles
    wrapped to [-pi, pi]."""
    d = state[1:] - state[:1]
    d[:, 3:6] = (d[:, 3:6] + np.pi) % (2 * np.pi) - np.pi
    return np.concatenate([d, (gripper[1:] - gripper[:1])[:, None]], axis=1)


def pair_motion(state: np.ndarray, gripper: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """All frame pairs i < j of one clip: the index pairs [P, 2] and their motion [P, 7]."""
    i, j = np.triu_indices(len(state), k=1)
    d = state[j] - state[i]
    d[:, 3:6] = (d[:, 3:6] + np.pi) % (2 * np.pi) - np.pi
    return np.stack([i, j], 1), np.concatenate([d, (gripper[j] - gripper[i])[:, None]], axis=1)


def ridge_r2(x_tr, y_tr, x_te, y_te, alpha: float = 1e-2) -> np.ndarray:
    """Per output column: R2 on the test rows of a ridge fit on the training rows (alpha relative to the mean
    diagonal of X^T X); inputs and outputs centred by the training means."""
    mx, my = x_tr.mean(0), y_tr.mean(0)
    a, b = x_tr - mx, y_tr - my
    g = a.T @ a
    g[np.diag_indices_from(g)] += alpha * np.trace(g) / len(g)
    w = np.linalg.solve(g, a.T @ b)
    pred = (x_te - mx) @ w + my
    ss_res = ((y_te - pred) ** 2).sum(0)
    ss_tot = ((y_te - y_te.mean(0)) ** 2).sum(0)
    r2 = 1 - ss_res / np.maximum(ss_tot, 1e-30)
    return np.where(ss_tot > 1e-12 * len(y_te), r2, np.nan)  # an axis that does not move has no R2


def distance_weights(d2: np.ndarray, motion: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Non-negative w [7] with d2 ~ sum_k w_k (motion_k / std_k)^2, scaled so that the largest is 1."""
    from scipy.optimize import nnls

    a = (motion / np.maximum(std, 1e-12)) ** 2
    w, _ = nnls(a, d2)
    return w / max(w.max(), 1e-30)


def principal(x: np.ndarray, k: int) -> np.ndarray:
    """The leading k principal directions [D, k] of the rows of x (centred)."""
    xt = torch.from_numpy(x - x.mean(0))
    _, _, v = torch.svd_lowrank(xt, q=min(k, min(xt.shape)), niter=4)
    return v.numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--head", required=True, help="output folder of plan_head.py (head.pt)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--components", type=int, default=256, help="principal components of the raw latent's changes")
    ap.add_argument("--alpha", type=float, default=1e-2)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    saved = torch.load(os.path.join(args.head, "head.pt"), map_location="cpu", weights_only=False)
    cfg = saved["config"]
    held_names = set()
    for item in cfg["eval"]:
        folder = item.split("=", 1)[1] if "=" in item else item
        held_names |= {c.name for c in load_folder(folder, cfg["actions"])}
    pool, folder_of = [], {}
    for folder in cfg["train"]:
        for c in load_folder(folder, cfg["actions"]):
            if c.name not in held_names:
                pool.append(c)
                folder_of[c.name] = folder
    train, val = split(pool, cfg["holdout"], cfg["seed"])  # the head's own split
    log.info("%d training clips, %d held out (the head's split)", len(train), len(val))
    head = PlanHead(train[0].tokens.shape[-1], tuple(saved["grid"]), dim=cfg["dim"], width=cfg["width"])
    head.load_state_dict(saved["state_dict"])
    head.eval()

    def states_of(clip):
        with np.load(os.path.join(folder_of[clip.name], clip.name + ".npz")) as x:
            s, g = np.asarray(x["state"], np.float64), np.asarray(x["gripper"], np.float64)
        return latent_states(s, clip.frames), latent_states(g[:, None], clip.frames)[:, 0]

    def changes(clips):
        raw, read, mot = [], [], []
        with torch.no_grad():
            for c in clips:
                s, g = states_of(c)
                r = c.raw.astype(np.float32)
                h = head_states(head, c, "cpu")
                raw.append(r[1:] - r[:1])
                read.append(h[1:] - h[:1])
                mot.append(motion_from_start(s, g))
        return np.concatenate(raw), np.concatenate(read), np.concatenate(mot)

    raw_tr, read_tr, mot_tr = changes(train)
    raw_te, read_te, mot_te = changes(val)
    std = mot_tr.std(0)
    basis = principal(raw_tr, args.components)
    r2_raw = ridge_r2(raw_tr @ basis, mot_tr, raw_te @ basis, mot_te, args.alpha)
    r2_read = ridge_r2(read_tr, mot_tr, read_te, mot_te, args.alpha)

    d2_raw, d2_read, pm = [], [], []
    with torch.no_grad():
        for c in val:
            s, g = states_of(c)
            idx, m = pair_motion(s, g)
            r = c.raw.astype(np.float64)
            h = head_states(head, c, "cpu")
            d2_raw.append(((r[idx[:, 1]] - r[idx[:, 0]]) ** 2).sum(1))
            d2_read.append(((h[idx[:, 1]] - h[idx[:, 0]]) ** 2).sum(1))
            pm.append(m)
    pm = np.concatenate(pm)
    w_raw = distance_weights(np.concatenate(d2_raw), pm, std)
    w_read = distance_weights(np.concatenate(d2_read), pm, std)

    lines = [
        "# Which motions the cost sees",
        "",
        f"Written by `scripts/plan_axes.py` for the head in `{args.head}`: {len(train)} training and {len(val)} "
        f"held-out real clips (the head's split). `std`: spread of the motion from frame 0 over the training clips "
        f"(metres, radians, gripper units). `R2`: the motion read from the change of the representation from frame "
        f"0 by a ridge fit on the training clips, on the held-out clips (raw latent: {basis.shape[1]} principal "
        "components). `distance`: how strongly the representation's squared distance between two frames grows with "
        "the axis, relative to the axis it grows with most (1), over all frame pairs of the held-out clips.",
        "",
        "| axis | std | R2 latent | R2 readout | distance latent | distance readout |",
        "|---|---|---|---|---|---|",
    ]
    for k, axis in enumerate(AXES):
        lines.append(
            f"| {axis} | {std[k]:.4f} | {r2_raw[k]:.2f} | {r2_read[k]:.2f} | {w_raw[k]:.2f} | {w_read[k]:.2f} |"
        )
    text = "\n".join(lines) + "\n"
    print(text)
    with open(args.out, "w") as fh:
        fh.write(text)
    print(args.out)


if __name__ == "__main__":
    main()
