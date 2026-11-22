"""Planning in the DiT's own feature space: does a straightened space plan better? (one GPU per model)

For one model (the released weights or --checkpoint) and the clips of the Bridge test split (frame 0 the start,
frame 12 the goal), in three parts:

1. Check (no planning). The tokens leaving block --block (1-based) are read for a clean latent noised to
   --feature-sigma, with every action zero and the start frame as the conditioning frame (`cosmos.block_features`),
   so that commanded actions cannot enter the features. The goal is embedded as the last latent frame of a clip that
   shows the start frame and then the goal frame held still (no frame of the demonstration in between). Along the
   real clip: the turn angle per token and per frame, the share of steps along which the distance to the goal falls,
   and, over all frames of all clips, the Spearman agreement between that distance and the gripper's distance to its
   final position. The same numbers for the VAE latent are the reference.

2. Planning. The cost of a move sequence is the RMS distance between the block features of the last imagined latent
   frame and the goal's, plus --ood times the penalty on moves beyond 2 std of the training moves (`ood_penalty`).
   CEM (velocity proposals, --samples x --rounds, polished) and gradient descent through the imagination
   (`planner.gd_plan`: --gd-inits sequences, --gd-iters Adam steps).

3. Judging, in one space for every model: the pose readout of --head (progress towards the real end frame), the
   planned translation against the real one, and the PSNR of the imagined end frame against the real one, for the
   real moves, standing still and each planner's moves.

Per clip <out>/<clip>.npz (skipped when done with the same settings), then <out>/summary.json and summary.md;
--table LABEL=FOLDER ... writes the comparison of several models.

    python scripts/plan_hidden.py --head $RESULTS_DIR/bridge/planhead/pose --checkpoint .../model_ema_bf16.pt \\
        --out $RESULTS_DIR/bridge/plan_hidden/straightB
"""

# ruff: noqa: B023  (the per-clip closures are called only within their own clip)
from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import sys
import time

import numpy as np
import torch
from scipy.stats import spearmanr

from cosmos_latents.cosmos import (
    ACTION_GUIDANCE,
    action_video,
    block_features,
    bridge_actions,
    decode,
    encode,
    imagine_batch,
    load_pipeline,
    make_batch,
    pixel_frames,
    zero_action_condition,
)
from cosmos_latents.curvature import curvature_loss, curvature_stats
from cosmos_latents.data import is_current, list_bridge
from cosmos_latents.planner import cem, gd_plan, ood_penalty, psnr, translation_agreement
from cosmos_latents.video import read_video, to_model_video

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plan_test import load_head, prior_std, readout_many  # noqa: E402

log = logging.getLogger("plan_hidden")
PLANS = ("real", "still", "cem", "gd")
COSTS = ("block", "block_std", "vae", "pixel")


def path_angles(z: torch.Tensor) -> tuple[float, float]:
    """(per token, per frame) mean turn angle in degrees of a path z [T, N, D]."""
    _, cos, w = curvature_loss(z[None].float())
    token = curvature_stats(cos, w).mean_angle
    _, cos, w = curvature_loss(z.reshape(1, z.shape[0], 1, -1).float())
    return token, curvature_stats(cos, w).mean_angle


def falls(d: np.ndarray) -> float:
    """Share of steps along which a distance falls."""
    return float(np.mean(np.diff(d) < 0)) if len(d) > 1 else float("nan")


def rms(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """RMS difference over all but the first dimension: a [B, ...] against b [...]."""
    return (((a - b) ** 2).flatten(1).mean(1) + 1e-12).sqrt()  # finite gradient at a distance of 0


def check_rows(records: list[dict]) -> dict:
    out = {"clips": len(records)}
    for space in ("block", "vae", "td"):
        if f"{space}_goal_distance" not in records[0]:
            continue
        if space == "td":
            out["td goal falls"] = float(np.nanmean([r["td_falls"] for r in records]))
            d = np.concatenate([r["td_goal_distance"] for r in records])
            p = np.concatenate([r["gripper_goal_distance"] for r in records])
            out["td rho"] = float(spearmanr(d, p).statistic) if len(d) > 2 else float("nan")
            continue
        out[f"{space} token angle"] = float(np.nanmean([r[f"{space}_token_angle"] for r in records]))
        out[f"{space} frame angle"] = float(np.nanmean([r[f"{space}_frame_angle"] for r in records]))
        out[f"{space} goal falls"] = float(np.nanmean([r[f"{space}_falls"] for r in records]))
        d = np.concatenate([r[f"{space}_goal_distance"] for r in records])
        p = np.concatenate([r["gripper_goal_distance"] for r in records])
        out[f"{space} rho"] = float(spearmanr(d, p).statistic) if len(d) > 2 else float("nan")
    return out


def plan_rows(records: list[dict], planners: list[str]) -> dict:
    out = {}
    for k in ["real", "still", *planners]:
        out[k] = {
            m: float(np.nanmean([r[f"{m}_{k}"] for r in records]))
            for m in ("progress", "psnr", "cost")
            if all(f"{m}_{k}" in r for r in records)
        }
        if k in planners:
            out[k]["translation cosine"] = float(np.nanmean([r[f"cosine_{k}"] for r in records]))
            out[k]["length ratio"] = float(np.nanmean([r[f"ratio_{k}"] for r in records]))
            out[k]["beats real"] = float(np.mean([r[f"cost_{k}"] <= r["cost_real"] for r in records]))
    return out


def summary_md(label: str, summary: dict) -> str:
    c = summary["check"]
    lines = [
        f"# Planning in block features: {label}",
        "",
        "## Check along the real clips",
        "",
        "| space | clips | token angle | frame angle | goal distance falls | rho with the gripper's distance to goal |",
        "|---|---|---|---|---|---|",
    ]
    for space, name in (("block", "block features"), ("vae", "VAE latent")):
        lines.append(
            f"| {name} | {c['clips']} | {c[f'{space} token angle']:.1f} | {c[f'{space} frame angle']:.1f} | "
            f"{100 * c[f'{space} goal falls']:.0f}% | {c[f'{space} rho']:.2f} |"
        )
    if "td rho" in c:
        lines.append(
            f"| temporal-distance head | {c['clips']} | | | {100 * c['td goal falls']:.0f}% | {c['td rho']:.2f} |"
        )
    if summary.get("plans"):
        lines += [
            "",
            "## Planning",
            "",
            "| moves | progress | psnr end | feature cost | cosine | length ratio | beats real |",
        ]
        lines.append("|---|---|---|---|---|---|---|")
        for k, v in summary["plans"].items():
            lines.append(
                f"| {k} | {v.get('progress', float('nan')):.2f} | {v.get('psnr', float('nan')):.1f} | "
                f"{v.get('cost', float('nan')):.4f} | {v.get('translation cosine', float('nan')):.2f} | "
                f"{v.get('length ratio', float('nan')):.2f} | "
                + (f"{100 * v['beats real']:.0f}% |" if "beats real" in v else " |")
            )
    return "\n".join(lines) + "\n"


def write_table(items: list[str], out: str) -> None:
    rows = []
    for item in items:
        label, folder = item.split("=", 1) if "=" in item else (os.path.basename(os.path.normpath(item)), item)
        with open(os.path.join(folder, "summary.json")) as fh:
            rows.append((label, json.load(fh)))
    lines = [
        "# Planning in block features",
        "",
        "Written by `scripts/plan_hidden.py`. Check: along the real clips, in block features and in the VAE latent. "
        "Planning: each model plans with the distance in its own block features; every plan is judged in the same "
        "pose readout (progress towards the real end frame) and by the PSNR of its end frame.",
        "",
        "## Check",
        "",
        "| model | clips | block token angle | block frame angle | block goal falls | block rho | VAE frame angle | "
        "VAE rho |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for label, s in rows:
        c = s["check"]
        td = f" (head: falls {100 * c['td goal falls']:.0f}%, rho {c['td rho']:.2f})" if "td rho" in c else ""
        lines.append(
            f"| {label}{td} | {c['clips']} | {c['block token angle']:.1f} | {c['block frame angle']:.1f} | "
            f"{100 * c['block goal falls']:.0f}% | {c['block rho']:.2f} | {c['vae frame angle']:.1f} | "
            f"{c['vae rho']:.2f} |"
        )
    lines += [
        "",
        "## Planning",
        "",
        "| model | planner | progress | psnr end | cosine | length ratio | beats real |",
        "|---|---|---|---|---|---|---|",
    ]
    for label, s in rows:
        plans = s.get("plans") or {}
        if "real" in plans:
            r = plans["real"]
            lines.append(f"| {label} | real moves | {r['progress']:.2f} | {r['psnr']:.1f} | | | |")
        for k in ("cem", "gd"):
            if k in plans:
                v = plans[k]
                lines.append(
                    f"| {label} | {k} | {v['progress']:.2f} | {v['psnr']:.1f} | {v['translation cosine']:.2f} | "
                    f"{v['length ratio']:.2f} | {100 * v['beats real']:.0f}% |"
                )
    text = "\n".join(lines) + "\n"
    print(text)
    with open(out, "w") as fh:
        fh.write(text)
    print(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--table", nargs="*", default=None, help="LABEL=FOLDER of finished runs: write their table to --out"
    )
    ap.add_argument("--head", help="the readout that judges every model (plan_head.py output, the pose head)")
    ap.add_argument("--model", default="robot/action-cond")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--experiment", default=None)
    ap.add_argument("--data", default=os.environ.get("DATA_DIR"))
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0, help="the noise of the imagination and of the feature pass")
    ap.add_argument(
        "--clip-seed",
        type=int,
        default=None,
        help="which test clips are drawn (default --seed)",
    )
    ap.add_argument(
        "--plan-seed", type=int, default=None, help="the planners' own randomness (default --seed); recorded when given"
    )
    ap.add_argument("--block", type=int, default=8)
    ap.add_argument("--feature-sigma", type=float, default=0.3)
    ap.add_argument("--num-steps", type=int, default=10)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--planners", nargs="*", default=["cem", "gd"], choices=["cem", "gd"])
    ap.add_argument("--samples", type=int, default=100)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--ood", type=float, default=1.0, help="weight of the penalty on moves beyond 2 std")
    ap.add_argument("--gd-inits", type=int, default=4)
    ap.add_argument("--gd-iters", type=int, default=20)
    ap.add_argument("--gd-lr", type=float, default=0.1)
    ap.add_argument(
        "--td-head",
        default=None,
        help="a temporal-distance head (td_head.py) on this model's block features: the cost is its distance "
        "to the goal instead of the RMS feature distance",
    )
    ap.add_argument(
        "--cost",
        default="block",
        choices=COSTS,
        help="what the planner compares with the goal: block (RMS of block features), block_std (the same with "
        "each channel standardised on the start and goal frames), vae (RMS of the last latent frame), pixel (RMS "
        "of the decoded last frame; sampling planner only)",
    )
    ap.add_argument("--guidance", type=float, default=ACTION_GUIDANCE)
    ap.add_argument("--resolution", default="256,320")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.table is not None:
        write_table(args.table, args.out)
        return
    if not args.head:
        ap.error("--head is required (or --table)")
    if args.td_head and args.cost != "block":
        ap.error("--td-head replaces the block cost; give no --cost with it")
    if args.cost == "pixel" and "gd" in args.planners:
        ap.error("--cost pixel: the gradient through the decoder does not fit; use --planners cem")

    settings = dict(
        checkpoint=os.path.abspath(args.checkpoint) if args.checkpoint else "released",
        head=os.path.abspath(args.head),
        block=args.block,
        feature_sigma=args.feature_sigma,
        num_steps=args.num_steps,
        planners=" ".join(args.planners),
        samples=args.samples,
        rounds=args.rounds,
        ood=args.ood,
        gd_inits=args.gd_inits,
        gd_iters=args.gd_iters,
        gd_lr=args.gd_lr,
        td_head=os.path.abspath(args.td_head) if args.td_head else "none",
        seed=args.seed,
    )
    if args.plan_seed is not None:
        settings["plan_seed"] = args.plan_seed
    if args.cost != "block":  # recorded only then, so that the runs made before this option stay current
        settings["cost"] = args.cost
    clip_seed = args.seed if args.clip_seed is None else args.clip_seed
    plan_seed = args.seed if args.plan_seed is None else args.plan_seed
    res = tuple(int(x) for x in args.resolution.split(","))
    device = torch.device("cuda")
    head, head_cfg = load_head(args.head, device)
    td = None
    if args.td_head:
        from cosmos_latents.tdcost import load_head as load_td
        from cosmos_latents.tdcost import pool_tokens

        td = load_td(args.td_head, device)
        for p_ in td.parameters():
            p_.requires_grad_(False)
    std = prior_std(head_cfg["train"][0])
    os.makedirs(args.out, exist_ok=True)

    def output_for(ann: str) -> str:
        return os.path.join(args.out, os.path.splitext(os.path.basename(ann))[0] + ".npz")

    pairs = list_bridge(args.data, args.n, seed=clip_seed, split="test")
    todo = [(v, a) for v, a in pairs if not is_current(output_for(a), **settings)]
    log.info("%s: %d of %d clips done", settings["checkpoint"], len(pairs) - len(todo), len(pairs))
    if todo:
        pipe = load_pipeline(args.model, args.checkpoint, args.experiment)
        model = pipe.model
        n_pix = pixel_frames(model)
        rng = np.random.default_rng(plan_seed)
        grad_checked = False
        for i, (video_path, ann) in enumerate(todo, 1):
            t0 = time.time()
            frames = read_video(video_path)
            with open(ann) as fh:
                meta = json.load(fh)
            if min(len(frames), len(meta["state"])) < n_pix:
                continue
            real = to_model_video(frames[:n_pix], res)
            goal_video = to_model_video(
                np.concatenate([frames[:1], np.repeat(frames[n_pix - 1 : n_pix], n_pix - 1, 0)]), res
            )
            z_real, z_goal = encode(model, real).cuda(), encode(model, goal_video).cuda()
            batch = make_batch(pipe, action_video(real[0, :, 0], n_pix))
            conds = {}

            def cond(n):
                if n not in conds:
                    conds[n] = zero_action_condition(pipe, batch, n)
                return conds[n]

            def features(z, grad=False):
                if not grad:
                    with torch.no_grad():
                        return block_features(model, cond(len(z)), z, args.block, args.feature_sigma, args.seed)
                from torch.utils.checkpoint import checkpoint

                return checkpoint(
                    block_features,
                    model,
                    cond(len(z)),
                    z,
                    args.block,
                    args.feature_sigma,
                    args.seed,
                    use_reentrant=False,
                )

            f_real = features(z_real)[0]  # [T, N, D]
            f_goal = features(z_goal)[0, -1]  # [N, D]
            s_goal = td(pool_tokens(f_goal)[None, None])[0, 0] if td is not None else None

            def goal_cost(f: torch.Tensor) -> torch.Tensor:
                """The cost of frames' block features f [B, N, D]: the temporal distance to the goal, or the RMS."""
                if td is None:
                    return rms(f, f_goal)
                return td.distance(td(pool_tokens(f)[:, None])[:, 0], s_goal)

            # per channel, over the tokens of the start frame and the goal (what the planner sees, nothing else)
            seen = torch.cat([f_real[0], f_goal]).float()
            mu, sd = seen.mean(0), seen.std(0)
            sd = sd.clamp_min(1e-3 * float(sd.mean()))
            goal_pixels = real[0, :, -1].cuda().float() / 127.5 - 1.0  # [3, H, W]

            def end_cost(z: torch.Tensor, grad: bool = False) -> torch.Tensor:
                """The planning cost [B] of imagined latents z [B, 16, T, h, w] (--cost)."""
                if args.cost == "vae":
                    return rms(z[:, :, -1].float(), z_goal[0, :, -1])
                if args.cost == "pixel":
                    with torch.no_grad():  # one clip at a time, as decode() does: [B, 3, H, W] in [-1, 1]
                        frames = torch.cat([model.decode(z[i : i + 1])[:, :, -1].float() for i in range(len(z))])
                    return rms(frames.clamp(-1, 1), goal_pixels)
                f = features(z, grad=grad)[:, -1]
                if args.cost == "block_std":
                    return rms((f.float() - mu) / sd, (f_goal.float() - mu) / sd)
                return goal_cost(f)

            states = np.asarray(meta["state"], np.float64)[:n_pix:4, :3]
            rec = {"gripper_goal_distance": np.linalg.norm(states - states[-1], axis=1)}
            rec["block_token_angle"], rec["block_frame_angle"] = path_angles(f_real)
            d_block = rms(f_real, f_goal).cpu().numpy()
            zr = z_real[0].permute(1, 2, 3, 0).reshape(z_real.shape[2], -1, z_real.shape[1])  # [T, h*w, C]
            rec["vae_token_angle"], rec["vae_frame_angle"] = path_angles(zr)
            d_vae = rms(z_real[0].transpose(0, 1), z_goal[0, :, -1]).cpu().numpy()
            rec.update(block_goal_distance=d_block, vae_goal_distance=d_vae, block_falls=falls(d_block))
            if td is not None:
                with torch.no_grad():
                    d_td = goal_cost(f_real).cpu().numpy()
                rec.update(td_goal_distance=d_td, td_falls=falls(d_td))
            rec["vae_falls"] = falls(d_vae)

            actions_real = bridge_actions(meta["state"], meta["continuous_gripper_state"])[: n_pix - 1]
            gripper = float(actions_real[0, 6])

            def imagine(seqs, grad=False):
                return imagine_batch(
                    pipe, batch, seqs, guidance=args.guidance, seed=args.seed, num_steps=args.num_steps, grad=grad
                )

            def cost_np(seqs: list[np.ndarray]) -> list[np.ndarray]:
                out = []
                for k in range(0, len(seqs), args.batch):
                    chunk = np.stack([np.asarray(a, np.float32) for a in seqs[k : k + args.batch]])
                    z = imagine(chunk)
                    with torch.no_grad():
                        d = end_cost(z).cpu().numpy() + args.ood * ood_penalty(chunk, std)
                    out.extend(np.array([[0.0], [float(v)]]) for v in d)
                return out

            def cost_torch(a: torch.Tensor) -> torch.Tensor:
                z = imagine(a, grad=True)
                return end_cost(z, grad=True) + args.ood * ood_penalty(a, std).to(z.device)

            if not grad_checked and "gd" in args.planners:
                # at standing still, away from the goal (the real moves can sit at the cost's minimum)
                a0 = np.zeros_like(actions_real[None])
                a0[..., 6] = gripper
                a = torch.as_tensor(a0, dtype=torch.float32).requires_grad_(True)
                cost_torch(a).sum().backward()
                log.info(
                    "gradient check: |d cost / d actions| = %.3e, peak memory %.1f GB",
                    float(a.grad.norm()),
                    torch.cuda.max_memory_allocated() / 2**30,
                )
                g = float(a.grad.norm())
                assert np.isfinite(g) and g > 0, f"no usable gradient reaches the actions ({g})"
                grad_checked = True

            plans = {"real": actions_real.astype(np.float32)}
            still = np.zeros_like(plans["real"])
            still[:, 6] = gripper
            plans["still"] = still
            if "cem" in args.planners:
                result = cem(
                    lambda a: cost_np([a])[0],
                    np.zeros(1),
                    steps=n_pix - 1,
                    std=std,
                    gripper=gripper,
                    samples=args.samples,
                    rounds=args.rounds,
                    seed=plan_seed,
                    cost="end",
                    proposal="velocity",
                    polish=True,
                    imagine_many=cost_np,
                )
                plans["cem"] = result.best.actions
            if "gd" in args.planners:
                inits = np.zeros((args.gd_inits, n_pix - 1, 7), np.float32)
                v = rng.normal(size=(args.gd_inits - 1, 1, 7)) * std
                inits[1:] = np.repeat(v, n_pix - 1, axis=1)
                inits[..., 6] = gripper
                plans["gd"] = gd_plan(cost_torch, inits, std, gripper, iters=args.gd_iters, lr=args.gd_lr).best

            names = list(plans)
            with torch.no_grad():
                z = imagine(np.stack([plans[k] for k in names]))
                s = readout_many(head, z)
                s_real = readout_many(head, z_real)[0]
                feat_cost = end_cost(z).cpu().numpy()
                d_start = float(np.linalg.norm(s_real[0] - s_real[-1]))
                end = real[0, :, -1].numpy()
                for j, k in enumerate(names):
                    rec[f"progress_{k}"] = 1.0 - float(np.linalg.norm(s[j, -1] - s_real[-1])) / max(d_start, 1e-12)
                    rec[f"psnr_{k}"] = psnr(decode(model, z[j : j + 1]).cpu().numpy()[:, -1], end)
                    rec[f"cost_{k}"] = float(feat_cost[j])
                    if k in args.planners:
                        rec[f"cosine_{k}"], rec[f"ratio_{k}"] = translation_agreement(plans[k], plans["real"])
            np.savez_compressed(
                output_for(ann),
                **{f"actions_{k}": v for k, v in plans.items()},
                **{k: np.asarray(v) for k, v in rec.items()},
                **{k: np.array(v) if not isinstance(v, str) else v for k, v in settings.items()},
            )
            log.info(
                "[%d/%d] %s: block frame angle %.1f, falls %.0f%% | %s | %.0f s",
                i,
                len(todo),
                os.path.basename(ann),
                rec["block_frame_angle"],
                100 * rec["block_falls"],
                " ".join(f"{k} {rec[f'progress_{k}']:.2f}" for k in names),
                time.time() - t0,
            )

    records = []
    for f in sorted(glob.glob(os.path.join(args.out, "*.npz"))):
        if is_current(f, **settings):
            with np.load(f) as x:
                records.append({k: (x[k] if x[k].ndim else float(x[k])) for k in x.files if k not in settings})
    summary = {"settings": settings, "check": check_rows(records), "plans": plan_rows(records, args.planners)}
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    text = summary_md(os.path.basename(os.path.normpath(args.out)), summary)
    with open(os.path.join(args.out, "summary.md"), "w") as fh:
        fh.write(text)
    print(text)


if __name__ == "__main__":
    main()
