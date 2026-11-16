"""Checks of the batched imagination before the planner relies on it (one GPU, a few minutes): on one Bridge test
clip (the first of the planning test's list), the real actions and a few random sequences are imagined

    1. through NVIDIA's sampler one at a time (`cosmos.generate`, what the planning test used so far),
    2. through `cosmos.imagine_batch` one at a time, and
    3. through `cosmos.imagine_batch` all at once,

and the table gives, per sequence, the largest difference between the three latents, the readout costs they give,
and the seconds per sequence of each way at every --steps; then the PSNR of the imagined end frame against the real
one under the real actions at every --steps (whether fewer sampling steps still follow the actions). Written to
--out as markdown.

    python scripts/plan_batch_check.py --head $RESULTS_DIR/bridge/planhead/vae \\
        --out $RESULTS_DIR/bridge/plan_batch_check.md
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time

import numpy as np
import torch

from cosmos_latents.cosmos import (
    ACTION_GUIDANCE,
    action_video,
    bridge_actions,
    decode,
    encode,
    generate,
    imagine_batch,
    load_pipeline,
    make_batch,
    pixel_frames,
)
from cosmos_latents.data import list_bridge
from cosmos_latents.planner import costs, psnr
from cosmos_latents.video import read_video, to_model_video

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plan_test import load_head, prior_std, readout, readout_many  # noqa: E402

log = logging.getLogger("plan_batch_check")


def timed(fn):
    torch.cuda.synchronize()
    t0 = time.time()
    out = fn()
    torch.cuda.synchronize()
    return out, time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--head", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="robot/action-cond")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--experiment", default=None)
    ap.add_argument("--data", default=os.environ.get("DATA_DIR"))
    ap.add_argument("--seed", type=int, default=0, help="the planning test's clip list and noise seed")
    ap.add_argument("--random", type=int, default=7, help="random sequences next to the real one")
    ap.add_argument("--steps", type=int, nargs="+", default=[35, 10])
    ap.add_argument("--batches", type=int, nargs="+", default=[8, 16])
    ap.add_argument("--guidance", type=float, default=ACTION_GUIDANCE)
    ap.add_argument("--resolution", default="256,320")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    res = tuple(int(x) for x in args.resolution.split(","))
    device = torch.device("cuda")
    head, head_cfg = load_head(args.head, device)
    std = prior_std(head_cfg["train"][0])

    video_path, ann = list_bridge(args.data, 16, seed=args.seed, split="test")[0]
    frames = read_video(video_path)
    with open(ann) as fh:
        meta = json.load(fh)
    pipe = load_pipeline(args.model, args.checkpoint, args.experiment)
    model = pipe.model
    n_pix = pixel_frames(model)
    real = to_model_video(frames[:n_pix], res)
    s_real = readout(head, encode(model, real)[0])
    s_goal = s_real[-1]
    actions_real = bridge_actions(meta["state"], meta["continuous_gripper_state"])[: n_pix - 1]
    rng = np.random.default_rng(args.seed)
    sequences = [actions_real.astype(np.float32)]
    for _ in range(args.random):
        a = (rng.normal(size=(n_pix - 1, 7)) * std).astype(np.float32)
        a[:, 6] = actions_real[0, 6]
        sequences.append(a)
    n = len(sequences)
    start = action_video(real[0, :, 0], n_pix)
    end_frame = real[0, :, -1].numpy()
    lines = [
        "# Batched imagination check",
        "",
        f"Written by `scripts/plan_batch_check.py`. Clip {os.path.splitext(os.path.basename(ann))[0]}, {n} sequences "
        f"(the real actions and {args.random} random ones), seed {args.seed}, guidance {args.guidance:g}. "
        "`max diff`: largest absolute difference between the latents of the two samplers (the latents have unit "
        "scale). `cost`: path cost of the readout under each sampler.",
        "",
    ]
    batch = make_batch(pipe, start)
    for steps in args.steps:
        # 1. NVIDIA's sampler, one at a time
        z_old, t_old = [], 0.0
        for a in sequences:
            z, dt = timed(
                lambda a=a, steps=steps: generate(
                    pipe, start, "", action=torch.from_numpy(a), guidance=args.guidance, seed=args.seed, num_steps=steps
                )[0].float()
            )
            z_old.append(z)
            t_old += dt
        # 2. the batched sampler, one at a time
        z_one, t_one = [], 0.0
        for a in sequences:
            z, dt = timed(
                lambda a=a, steps=steps: imagine_batch(
                    pipe, batch, a[None], guidance=args.guidance, seed=args.seed, num_steps=steps
                )
            )
            z_one.append(z[0])
            t_one += dt
        # 3. the batched sampler, b at a time
        per_batch = {}
        z_many = None
        for b in args.batches:
            zs, t_b = [], 0.0
            for i in range(0, n, b):
                chunk = np.stack(sequences[i : i + b])
                z, dt = timed(
                    lambda chunk=chunk, steps=steps: imagine_batch(
                        pipe, batch, chunk, guidance=args.guidance, seed=args.seed, num_steps=steps
                    )
                )
                zs.extend(z[j] for j in range(len(z)))
                t_b += dt
            per_batch[b] = (zs, t_b / n)
            z_many = zs if z_many is None else z_many
        lines += [
            f"## {steps} sampling steps",
            "",
            f"Seconds per sequence: NVIDIA's sampler {t_old / n:.2f}, batched one at a time {t_one / n:.2f}, "
            + ", ".join(f"batched {b} at a time {per_batch[b][1]:.2f}" for b in args.batches)
            + ".",
            "",
            "| sequence | cost NVIDIA | cost batched (1) | cost batched ("
            + str(args.batches[0])
            + ") | max diff 1 vs NVIDIA | max diff batch vs 1 |",
            "|---|---|---|---|---|---|",
        ]
        for i in range(n):
            c_old = costs(readout(head, z_old[i]), s_goal)[0]
            c_one = costs(readout(head, z_one[i]), s_goal)[0]
            c_many = costs(readout_many(head, z_many[i][None])[0], s_goal)[0]
            d_one = float((z_one[i] - z_old[i]).abs().max())
            d_many = float((z_many[i] - z_one[i]).abs().max())
            name = "real" if i == 0 else f"random {i}"
            lines.append(f"| {name} | {c_old:.4f} | {c_one:.4f} | {c_many:.4f} | {d_one:.2e} | {d_many:.2e} |")
        # the end frame under the real actions
        frame_old = decode(model, z_old[0][None]).cpu().numpy()[:, -1]
        frame_many = decode(model, z_many[0][None]).cpu().numpy()[:, -1]
        lines += [
            "",
            f"PSNR of the imagined end frame against the real one under the real actions: NVIDIA's sampler "
            f"{psnr(frame_old, end_frame):.1f} dB, batched {psnr(frame_many, end_frame):.1f} dB.",
            "",
        ]
        log.info("\n".join(lines[-(n + 10) :]))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(args.out)


if __name__ == "__main__":
    main()
