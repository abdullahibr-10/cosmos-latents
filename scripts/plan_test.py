"""Offline planning test on Bridge: with Cosmos as the world model and the distance readout of scripts/plan_head.py as
the cost, can a sampling planner find the actions of a demonstration from its first and its goal frame? (one GPU,
about 15 minutes per clip with the defaults)

Per clip of the Bridge test split: frame 0 is the start, frame 12 the goal (one call of the model: 12 actions, 4
latent frames; on this horizon the real hand gets closer to the goal in 96% of the steps). An action sequence is
scored by imagining the 13 frames from frame 0 under it, reading s of the imagined latent frames with the head, and
taking the mean distance to s(goal) (path cost; the distance of the last frame is the terminal cost). The planner is
the cross-entropy method of cosmos_latents.planner: K sequences per round from a Gaussian (the standard deviation of
the training clips' actions, the gripper held at its start state), the top quarter refit, ROUNDS rounds, the same
noise seed for every generation of a clip, so that candidates differ in their actions only. --proposal steps draws
every step on its own; --proposal velocity draws one velocity per segment of the sequence plus small per-step noise,
the shape of Bridge demonstrations. Scored next to it: the demonstration's own actions (what the planner should find)
and zero actions (standing still). --init demo starts the search at the demonstration's own parameters (its mean
velocity per segment, or its steps) with --init-std times the prior's spread: an oracle start, which says whether the
cost keeps a planner at the demonstration or draws it away from it (towards overshooting, say), without the search
having to find it first. --polish scores the winner's velocities once more without their per-step noise at the end
(one generation) and keeps that if it is better: the noise is for the search, not for the answer. --batch B imagines
B sequences in one sampling run (cosmos.imagine_batch: the same noise and timesteps, the start frame encoded once, no
unconditional pass at guidance 0), which is where the time goes; --num-steps sets the sampling steps of every
generation. Neither changes what is planned, only how fast; a clip counts as done whatever they were.

Per clip (<clip>.npz): the planned and the real actions, the three costs, the progress towards the goal in the
readout (1 - distance of the imagined end frame to the goal / distance of the start frame), the total translation of
the planned sequence against the real one (cosine, length ratio), and the PSNR between the imagined end frame and the
real end frame under the planned, the real and zero actions (the real actions give the model's own faithfulness, the
ceiling). Clips already written with the same settings are skipped. Then summary.md and summary.json with the means.

    python scripts/plan_test.py --head $RESULTS_DIR/bridge/planhead/vae --out $RESULTS_DIR/bridge/plantest/released
    python scripts/plan_test.py --head ... --checkpoint .../iter_000020000/model_ema_bf16.pt --out .../plantest/RUN
    python scripts/plan_test.py --table released=$RESULTS_DIR/bridge/plantest/released RUN=... --out .../table.md
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import os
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
from cosmos_latents.curvature import latent_tokens
from cosmos_latents.data import is_current, list_bridge
from cosmos_latents.planhead import PlanHead
from cosmos_latents.planner import (
    PROPOSALS,
    action_std,
    cem,
    psnr,
    score,
    sequence_params,
    summarize,
    table,
    translation_agreement,
)
from cosmos_latents.video import read_video, to_model_video

log = logging.getLogger("plan_test")
RECORD_KEYS = [
    "cost_real",
    "cost_planned",
    "cost_still",
    "end_cost_real",
    "end_cost_planned",
    "end_cost_still",
    "progress_real",
    "progress_planned",
    "progress_still",
    "translation_cosine",
    "length_ratio",
    "psnr_real",
    "psnr_planned",
    "psnr_still",
    "evaluations",
]


def load_head(folder: str, device) -> tuple[PlanHead, dict]:
    saved = torch.load(os.path.join(folder, "head.pt"), map_location="cpu", weights_only=False)
    cfg = saved["config"]
    grid = tuple(int(v) for v in saved["grid"])
    c_in = saved["state_dict"]["embed.weight"].shape[1]
    head = PlanHead(c_in, grid, dim=cfg["dim"], width=cfg["width"])
    head.load_state_dict(saved["state_dict"])
    return head.to(device).eval(), cfg


@torch.no_grad()
def readout(head: PlanHead, z: torch.Tensor) -> np.ndarray:
    """Latent [16, T, h, w] (any device) -> s [T, dim] (float64, CPU), through the head's 2 x 2 patch tokens."""
    return readout_many(head, z[None])[0]


@torch.no_grad()
def readout_many(head: PlanHead, z: torch.Tensor) -> np.ndarray:
    """Latents [B, 16, T, h, w] -> s [B, T, dim] (float64, CPU)."""
    tokens = latent_tokens(z.float().to(next(head.parameters()).device), "patch", 2)
    return head(tokens).double().cpu().numpy()


def imaginers(pipe, head: PlanHead, video: torch.Tensor, args):
    """(imagine_latent, imagine, imagine_many) for one start frame: the latent the model generates under an action
    sequence [12, 7], its readout [4, dim], and the readouts of a list of sequences. Every generation uses the same
    noise seed. With --batch 0 every sequence goes through NVIDIA's sampler on its own (`cosmos.generate`) and
    imagine_many is None; with --batch B the sequences go through `cosmos.imagine_batch`, B at a time."""
    if args.batch > 0:
        batch = make_batch(pipe, video)

        def latents_of(sequences: list[np.ndarray]) -> list[torch.Tensor]:
            out = []
            for i in range(0, len(sequences), args.batch):
                chunk = np.stack([np.asarray(a, np.float32) for a in sequences[i : i + args.batch]])
                z = imagine_batch(pipe, batch, chunk, guidance=args.guidance, seed=args.seed, num_steps=args.num_steps)
                out.extend(z[j] for j in range(len(z)))
            return out

        def imagine_latent(actions: np.ndarray) -> torch.Tensor:
            return latents_of([actions])[0]

        def imagine_many(sequences: list[np.ndarray]) -> list[np.ndarray]:
            zs = latents_of(sequences)
            return list(readout_many(head, torch.stack(zs)))

        def imagine(actions: np.ndarray) -> np.ndarray:
            return imagine_many([actions])[0]

        return imagine_latent, imagine, imagine_many

    def imagine_latent(actions: np.ndarray) -> torch.Tensor:
        z = generate(
            pipe,
            video,
            "",
            action=torch.from_numpy(np.asarray(actions, np.float32)),
            guidance=args.guidance,
            seed=args.seed,
            num_steps=args.num_steps,
        )
        return z[0].float()

    def imagine(actions: np.ndarray) -> np.ndarray:
        return readout(head, imagine_latent(actions))

    return imagine_latent, imagine, None


def prior_std(folder: str, limit: int = 300) -> np.ndarray:
    """Standard deviation of NVIDIA's actions over the clips of a folder of exp1_encoder.py outputs."""
    files = sorted(glob.glob(os.path.join(folder, "*.npz")))[:limit]
    if not files:
        raise FileNotFoundError(f"no clips in {folder} for the action prior")
    acts = []
    for f in files:
        with np.load(f) as x:
            acts.append(bridge_actions(x["state"], x["gripper"]))
    return action_std(acts)


def write_table(items: list[str], out: str) -> None:
    rows = []
    for item in items:
        label, folder = item.split("=", 1) if "=" in item else (os.path.basename(os.path.normpath(item)), item)
        with open(os.path.join(folder, "summary.json")) as fh:
            rows.append({"run": label, **json.load(fh)["summary"]})
    text = table(rows)
    print(text)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as fh:
        fh.write(
            "# Offline planning test\n\nWritten by `scripts/plan_test.py`. cost: mean distance of the imagined frames "
            "to the goal in the readout (path cost), under the real actions, the planned actions and zero actions "
            "(still). planned beats real: share of clips where the planner's cost is at most the demonstration's. "
            "progress: 1 - distance of the imagined end frame to the goal / distance of the start frame. "
            "translation cosine and length ratio: the planned total translation against the real one. psnr: imagined "
            "end frame against the real end frame.\n\n" + text
        )
    print(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--head", help="output folder of plan_head.py with head.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--table", nargs="*", default=None, help="LABEL=FOLDER of finished runs: write their table to --out"
    )
    ap.add_argument("--model", default="robot/action-cond")
    ap.add_argument("--checkpoint", default=None, help="a .pt of EMA weights from our training instead of --model's")
    ap.add_argument("--experiment", default=None, help="config of --checkpoint (default: the training recipe)")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--split", default="test", choices=["train", "val", "test", "all"])
    ap.add_argument("--seed", type=int, default=0, help="clip choice, noise of every generation, and the planner")
    ap.add_argument("--data", default=os.environ.get("DATA_DIR"))
    ap.add_argument("--actions-from", default=None, help="exp1 clips for the action prior (default: the head's)")
    ap.add_argument("--samples", type=int, default=16, help="sequences per round")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument(
        "--cost",
        default="path",
        choices=["path", "end", "both"],
        help="path: mean distance of the imagined frames "
        "to the goal (rewards getting there early); end: the last frame; both: their mean",
    )
    ap.add_argument(
        "--proposal",
        default="steps",
        choices=list(PROPOSALS),
        help="steps: every step drawn on its own; velocity: "
        "one velocity per segment plus per-step noise (demonstration-shaped sequences)",
    )
    ap.add_argument("--segments", type=int, default=1, help="velocity proposals: segments per sequence")
    ap.add_argument("--noise", type=float, default=0.3, help="velocity proposals: per-step noise, times the std")
    ap.add_argument(
        "--init",
        default="zero",
        choices=["zero", "demo"],
        help="where round 1 is centred: zero (the prior) or demo, the demonstration's own parameters (an oracle "
        "start: what the cost makes of the demonstration)",
    )
    ap.add_argument("--init-std", type=float, default=1.0, help="spread of round 1, times the prior's")
    ap.add_argument(
        "--polish",
        action="store_true",
        help="velocity proposals: score the winner's velocities once more without per-step noise, keep the better",
    )
    ap.add_argument("--num-steps", type=int, default=int(os.environ.get("NUM_STEPS", 35)))
    ap.add_argument(
        "--batch",
        type=int,
        default=0,
        help="sequences imagined together in one sampling run (cosmos.imagine_batch); 0: one at a time through "
        "NVIDIA's sampler. The results are the same up to arithmetic; the batch only sets the speed",
    )
    ap.add_argument("--guidance", type=float, default=ACTION_GUIDANCE)
    ap.add_argument("--resolution", default="256,320", help="H,W")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.table is not None:
        write_table(args.table, args.out)
        return
    if not args.head:
        ap.error("--head is required (or --table)")

    checkpoint = os.path.abspath(args.checkpoint) if args.checkpoint else "released"
    settings = dict(
        checkpoint=checkpoint,
        head=os.path.abspath(args.head),
        samples=args.samples,
        rounds=args.rounds,
        cost=args.cost,
        proposal=args.proposal,
        segments=args.segments,
        noise=args.noise,
        init=args.init,
        init_std=args.init_std,
        polish=args.polish,
        num_steps=args.num_steps,
        guidance=args.guidance,
        seed=args.seed,
    )
    res = tuple(int(x) for x in args.resolution.split(","))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    head, head_cfg = load_head(args.head, device)
    std = prior_std(args.actions_from or head_cfg["train"][0])
    log.info("action prior std per dimension: %s", np.array2string(std, precision=3))

    def output_for(ann: str) -> str:
        return os.path.join(args.out, os.path.splitext(os.path.basename(ann))[0] + ".npz")

    pairs = list_bridge(args.data, args.n, seed=args.seed, split=args.split)
    todo = [(v, a) for v, a in pairs if not is_current(output_for(a), **settings)]
    log.info("%s: %d of %d clips done", checkpoint, len(pairs) - len(todo), len(pairs))

    if todo:
        pipe = load_pipeline(args.model, args.checkpoint, args.experiment)
        model = pipe.model
        n_pix = pixel_frames(model)
        os.makedirs(args.out, exist_ok=True)
        for i, (video_path, ann) in enumerate(todo, 1):
            name = os.path.splitext(os.path.basename(ann))[0]
            frames = read_video(video_path)
            with open(ann) as fh:
                meta = json.load(fh)
            if min(len(frames), len(meta["state"])) < n_pix:
                log.info("skip %s: fewer than %d frames", name, n_pix)
                continue
            t0 = time.time()
            real = to_model_video(frames[:n_pix], res)  # [1, 3, 13, H, W] uint8
            z_real = encode(model, real)[0]  # [16, 4, h, w]
            s_real = readout(head, z_real)
            s_goal, d_start = s_real[-1], float(np.linalg.norm(s_real[0] - s_real[-1]))
            actions_real = bridge_actions(meta["state"], meta["continuous_gripper_state"])[: n_pix - 1]
            gripper = float(actions_real[0, 6])
            imagine_latent, imagine, imagine_many = imaginers(pipe, head, action_video(real[0, :, 0], n_pix), args)
            result = cem(
                imagine,
                s_goal,
                steps=n_pix - 1,
                std=std,
                gripper=gripper,
                samples=args.samples,
                rounds=args.rounds,
                seed=args.seed,
                cost=args.cost,
                proposal=args.proposal,
                segments=args.segments,
                noise=args.noise,
                init_mean=sequence_params(actions_real, args.proposal, args.segments) if args.init == "demo" else None,
                init_std=args.init_std,
                polish=args.polish,
                imagine_many=imagine_many,
            )
            planned = result.best
            still = np.zeros_like(actions_real)
            still[:, 6] = gripper
            scored = {"real": score(imagine, actions_real, s_goal), "still": score(imagine, still, s_goal)}
            scored["planned"] = planned
            end_frame = real[0, :, -1].numpy()
            record = {"evaluations": result.evaluations + 2}
            psnrs = {}
            for key, sc in scored.items():
                z = imagine_latent(sc.actions)  # once more for the decoded end frame (the same seed, the same latent)
                frame = decode(model, z[None]).cpu().numpy()[:, -1]
                psnrs[key] = psnr(frame, end_frame)
                record[f"cost_{key}"] = sc.path_cost
                record[f"end_cost_{key}"] = sc.end_cost
                record[f"progress_{key}"] = 1.0 - sc.end_cost / max(d_start, 1e-12)
                record[f"psnr_{key}"] = psnrs[key]
            record["translation_cosine"], record["length_ratio"] = translation_agreement(planned.actions, actions_real)
            np.savez_compressed(
                output_for(ann),
                batch=np.array(args.batch),
                actions_planned=planned.actions,
                actions_real=actions_real.astype(np.float32),
                s_real=s_real,
                s_planned=planned.s,
                s_still=scored["still"].s,
                s_imagined_real=scored["real"].s,
                d_start=np.array(d_start),
                round_costs=np.array([[c.path_cost for c in r] for r in result.rounds]),
                **{k: np.array(v) for k, v in record.items()},
                **{k: np.array(v) if not isinstance(v, str) else v for k, v in settings.items()},
            )
            log.info(
                "[%d/%d] %s: cost real %.3f planned %.3f still %.3f | progress real %.2f planned %.2f | "
                "translation cos %.2f ratio %.2f | psnr real %.1f planned %.1f still %.1f | %d generations, %.0f s",
                i,
                len(todo),
                name,
                record["cost_real"],
                record["cost_planned"],
                record["cost_still"],
                record["progress_real"],
                record["progress_planned"],
                record["translation_cosine"],
                record["length_ratio"],
                record["psnr_real"],
                record["psnr_planned"],
                record["psnr_still"],
                record["evaluations"] + 3,
                time.time() - t0,
            )

    records = []
    for f in sorted(glob.glob(os.path.join(args.out, "*.npz"))):
        if not is_current(f, **settings):
            continue  # a clip made with other settings (a smoke, an earlier planner) does not enter the summary
        with np.load(f) as x:
            if all(k in x.files for k in RECORD_KEYS):
                records.append({k: float(x[k]) for k in RECORD_KEYS})
    summary = summarize(records)
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump({"settings": settings, "summary": summary}, fh, indent=1)
    text = table([{"run": os.path.basename(os.path.normpath(args.out)), **summary}])
    with open(os.path.join(args.out, "summary.md"), "w") as fh:
        fh.write(text)
    print(text)


if __name__ == "__main__":
    main()
