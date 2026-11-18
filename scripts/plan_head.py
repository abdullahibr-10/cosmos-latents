"""Post hoc planning readout (loss C) on frozen latents: trains the head of cosmos_latents.planhead on real Bridge
clips and reports what a planner needs, for three readouts of every set of clips:
    end effector   the real end-effector position itself (the ceiling: rho 1, the turn angle of the motion)
    raw latent     the flattened latent, with a linear least-squares fit of its steps to the actions
    head           the trained head: s = g(latent frame), steps ~ W A
on the training clips, the held-out real clips, and the real and the generated clips of every --eval folder
(outputs of scripts/exp_denoiser.py, one folder per checkpoint; their clips are left out of the training set).
--train takes outputs of scripts/exp1_encoder.py (z_clip, up to 13 latent frames) or of exp_denoiser.py (z_real).
Actions are NVIDIA's (--actions model, in the gripper's frame, what the model and a planner use) or pose differences
in the world frame (--actions world, a control under which a readout of the pose is exactly linear). One GPU,
minutes; the CPU does it in an hour.

    python scripts/plan_head.py --train $RESULTS_DIR/bridge/planhead/real \
        --eval released=$RESULTS_DIR/exp3 straightA=$RESULTS_DIR/bridge/angles/2b_bridge_256_straightA_020000 \
        --out $RESULTS_DIR/bridge/planhead/vae
"""

from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import logging
import os
import time

import numpy as np
import torch

from cosmos_latents.planhead import (
    Clip,
    PlanHead,
    Readout,
    clip_from_latent,
    clip_from_tokens,
    evaluate_readout,
    fit_head,
    fit_linear,
    gripper_delta,
    head_states,
    pose_scale,
    pose_targets,
    table,
    world_actions,
)

log = logging.getLogger("plan_head")


def actions_of(state: np.ndarray, gripper: np.ndarray, kind: str) -> np.ndarray:
    """Actions per pixel step [T - 1, 7], with the gripper state replaced by its change (`planhead.gripper_delta`)."""
    if kind == "world":
        return gripper_delta(world_actions(state, gripper), gripper)
    from cosmos_latents.cosmos import bridge_actions

    return gripper_delta(bridge_actions(state, gripper), gripper)


def cut(clip: Clip, start: int) -> Clip:
    """The clip from latent frame `start` on (frames before the last conditioning frame are left out, as in
    scripts/straighten_angles.py)."""
    if start <= 0:
        return clip
    return dataclasses.replace(
        clip,
        tokens=clip.tokens[start:],
        raw=clip.raw[start:],
        pos=clip.pos[start:],
        actions=clip.actions[start:],
        pose=None if clip.pose is None else clip.pose[start:],
        target=None if clip.target is None else clip.target[start:],
    )


def load_folder(folder: str, actions: str, generated: bool = False) -> list[Clip]:
    """Clips of a folder of exp1_encoder.py or exp_denoiser.py outputs: the real clip (z_clip or z_real), or with
    `generated` the generated one (z_gen) with the real clip's states and actions, on the frames both have. Files
    with a `tokens` key hold a DiT block's tokens [T, N, C] on the grid `token_grid` instead of a latent."""
    files = sorted(glob.glob(os.path.join(folder, "*.npz")))
    if not files:
        raise FileNotFoundError(f"no clips in {folder}")
    clips = []
    for f in files:
        name = os.path.splitext(os.path.basename(f))[0]
        with np.load(f) as x:
            state, gripper = np.asarray(x["state"], np.float64), np.asarray(x["gripper"], np.float64)
            act = actions_of(state, gripper, actions)
            nc = int(x["n_cond"]) if "n_cond" in x.files else 1
            if "tokens" in x.files:
                key = "tokens_gen" if generated else "tokens"
                clip = clip_from_tokens(name, x[key], x["token_grid"], state, act, gripper=gripper)
            else:
                if "z_clip" in x.files:
                    if generated:
                        raise ValueError(f"{f} holds encoder outputs only, nothing generated")
                    z = x["z_clip"]
                else:
                    zr, zg = x["z_real"], x["z_gen"]
                    L = min(len(zr), len(zg))
                    z = (zg if generated else zr)[:L]
                clip = clip_from_latent(name, z, x["latent_shape"], state, act, gripper=gripper)
        clip = cut(clip, nc - 1)
        if clip.frames >= 2:
            clips.append(clip)
    return clips


def split(clips: list[Clip], holdout: float, seed: int) -> tuple[list[Clip], list[Clip]]:
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(clips))
    n_val = int(round(holdout * len(clips)))
    val = {order[i] for i in range(n_val)}
    return [c for i, c in enumerate(clips) if i not in val], [c for i, c in enumerate(clips) if i in val]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", nargs="+", required=True, help="folders of real clips")
    ap.add_argument("--eval", nargs="*", default=[], help="LABEL=FOLDER of exp_denoiser.py outputs per checkpoint")
    ap.add_argument("--out", required=True)
    ap.add_argument("--actions", default="model", choices=["model", "world"])
    ap.add_argument("--holdout", type=float, default=0.1, help="share of the training clips kept for validation")
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lambda-dist", type=float, default=1.0, help="weight of the distance alignment; 0 turns it off")
    ap.add_argument(
        "--target",
        default="position",
        choices=["position", "pose"],
        help="what the distance alignment matches: position, the gripper's x, y, z in metres; pose, the 7-axis pose "
        "(x, y, z, roll, pitch, yaw, gripper) with each axis divided by its spread over the training clips",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    torch.manual_seed(args.seed)

    evals = []
    for item in args.eval:
        label, folder = item.split("=", 1) if "=" in item else (os.path.basename(os.path.normpath(item)), item)
        evals.append((label, folder))
    held_names = set()
    eval_sets = []
    for label, folder in evals:
        real, gen = load_folder(folder, args.actions), load_folder(folder, args.actions, generated=True)
        held_names |= {c.name for c in real}
        eval_sets += [(f"{label} real", real), (f"{label} generated", gen)]
        log.info("%s: %d real and %d generated clips from %s", label, len(real), len(gen), folder)

    pool = []
    for folder in args.train:
        clips = load_folder(folder, args.actions)
        kept = [c for c in clips if c.name not in held_names]
        log.info(
            "%s: %d clips, %d used (%d are evaluation clips)", folder, len(clips), len(kept), len(clips) - len(kept)
        )
        pool += kept
    if not pool:
        raise SystemExit("no training clips")
    train, val = split(pool, args.holdout, args.seed)
    log.info(
        "%d training clips, %d held out, %.1f latent frames per clip, actions: %s",
        len(train),
        len(val),
        np.mean([c.frames for c in pool]),
        args.actions,
    )
    scale = None
    if args.target == "pose":
        scale = pose_scale(train)
        train, val = pose_targets(train, scale), pose_targets(val, scale)
        log.info("pose target, spread per axis: %s", np.array2string(scale, precision=4))
    sets = [("train", train)] + ([("held-out real", val)] if val else []) + eval_sets

    device = torch.device(args.device)
    head = PlanHead(train[0].tokens.shape[-1], train[0].grid, dim=args.dim, width=args.width).to(device)
    log.info("head: %d parameters on %s, grid %s", sum(p.numel() for p in head.parameters()), device, train[0].grid)
    t0 = time.time()
    logs = fit_head(
        head,
        train,
        val,
        epochs=args.epochs,
        batch_size=args.batch,
        lr=args.lr,
        lambda_dist=args.lambda_dist,
        seed=args.seed,
        device=device,
        log=log.info,
    )
    log.info("trained in %.0f s", time.time() - t0)

    W_pos = fit_linear([c.pos for c in train], [c.actions for c in train])
    W_raw = fit_linear([c.raw.astype(np.float64) for c in train], [c.actions for c in train])
    W_head = head.W.detach().cpu().numpy().astype(np.float64)
    readouts = [
        Readout("end effector", lambda c: c.pos, W_pos),
        Readout("raw latent", lambda c: c.raw.astype(np.float64), W_raw),
        Readout("head", lambda c: head_states(head, c, device), W_head),
    ]
    rows = []
    for set_name, clips in sets:
        for r in readouts:
            if r.name == "end effector" and set_name.endswith("generated"):
                continue  # the real motion, the same row as for the real clips
            rows.append({"set": set_name, "readout": r.name, **evaluate_readout(r, clips)})
            log.info("%s", " | ".join(f"{k} {v}" for k, v in rows[-1].items()))
    text = table(rows)
    print(text)

    os.makedirs(args.out, exist_ok=True)
    scale_list = None if scale is None else scale.tolist()
    torch.save(
        {"state_dict": head.state_dict(), "config": vars(args), "grid": head.grid, "pose_scale": scale_list},
        os.path.join(args.out, "head.pt"),
    )
    with open(os.path.join(args.out, "results.json"), "w") as fh:
        json.dump(
            {
                "settings": vars(args),
                "pose_scale": scale_list,
                "rows": rows,
                "epochs": [dataclasses.asdict(e) for e in logs],
            },
            fh,
            indent=1,
        )
    with open(os.path.join(args.out, "results.md"), "w") as fh:
        fh.write(
            "# Planning readout on frozen latents\n\nWritten by `scripts/plan_head.py`. "
            f"{len(train)} training clips, {len(val)} held out, actions: {args.actions}, "
            f"lambda_dist {args.lambda_dist}, distance target {args.target}, dim {args.dim}, {args.epochs} epochs.\n\n"
            "rho: Spearman agreement between the distance of the readout's states and the end-effector distance "
            "over all frame pairs of a clip, mean over clips. turn angle: of the path of states. goal distance "
            "falls: share of steps along which the distance to the clip's last state falls. action R2: how much of "
            "the variance of the steps the linear action model W A explains, over all steps of the set. "
            "translation error: median over clips of the relative error of the total translation a planner with "
            "W would read off s_T - s_0 against the real one; cosine: mean direction agreement.\n\n" + text
        )
    print(os.path.join(args.out, "results.md"))


if __name__ == "__main__":
    main()
