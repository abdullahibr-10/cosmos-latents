"""Latent paths for the PCA comparison: the same Bridge and PointMaze videos through the three Cosmos stages.

    select   pick the videos and store their frames                  <out>/videos/<id>.npz
    base     2B/post-trained: encoder output of the real video at 256x320 (as in Exp 1 and for the action model),
             and the base denoiser output at its own 704x1280 given frame 0 + text
                                                                    <out>/cosmos/<id>.base.npz
    action   robot/action-cond: action denoiser output given frame 0 + actions, 4 chained calls of 13 frames
                                                                    <out>/cosmos/<id>.action.npz

Each stage runs in its own process (one checkpoint per process, as in the repo's inference scripts) and skips videos
whose output exists with the same guidance. PointMaze actions are the ball's displacement in the arm's x-y
translation, scaled to the Bridge clips' median step; the action model was not trained on this.

    python scripts/pca_paths.py select --out $RESULTS_DIR/pca
    python scripts/pca_paths.py base   --out $RESULTS_DIR/pca
    python scripts/pca_paths.py action --out $RESULTS_DIR/pca
"""

import argparse
import glob
import logging
import os

import numpy as np
import torch
import torch.nn.functional as F

from cosmos_latents.cosmos import (
    ACTION_GUIDANCE,
    bridge_actions,
    condition_video,
    decode,
    encode,
    flatten,
    generate,
    generate_action_chain,
    load_pipeline,
    pixel_frames,
    planar_actions,
)
from cosmos_latents.data import is_current, load_samples, select_bridge, select_maze
from cosmos_latents.video import latent_length, to_model_video

log = logging.getLogger("pca_paths")

SMALL = (256, 320)  # Exp 1 / Exp 3 resolution
PREVIEW = (176, 320)  # stored size of the base model's 704x1280 output


def stage_select(args):
    vdir = os.path.join(args.out, "videos")
    if len(glob.glob(os.path.join(vdir, "*.npz"))) >= 2 * args.k and not args.reselect:
        log.info("videos already selected")
        return
    if (args.frames - 1) % 4:
        raise SystemExit("--frames must be 1 + 4k")
    samples = select_maze(args.maze, args.k, args.frames, args.maze_stride)
    samples = select_bridge(args.data, args.k, args.frames, pool=args.bridge_pool) + samples
    stale = [os.path.join(args.out, d, "*") for d in ("videos", "cosmos", "dino")]
    for f in sum((glob.glob(p) for p in stale), []):
        os.remove(f)
    for s in samples:
        s.save(os.path.join(vdir, f"{s.id}.npz"))
        log.info("%s: %s, %s, stride %d", s.id, s.label, s.frames.shape, s.stride)


def stage_base(args):
    samples = pending(args.out, load_samples(os.path.join(args.out, "videos")), "base", args.guidance_base)
    if not samples:
        return
    pipe = load_pipeline("2B/post-trained")
    model = pipe.model
    n_pix, res = pixel_frames(model), tuple(model.get_video_height_width())
    for s in samples:
        n_latent = latent_length(len(s.frames))
        z_enc = encode(model, to_model_video(s.frames, SMALL, s.fit))[0]
        video = condition_video(to_model_video(s.frames[:1], res, s.fit), n_pix)
        z = generate(pipe, video, s.prompt, guidance=args.guidance_base, seed=args.seed, num_steps=args.num_steps)
        preview = decode(model, z)[:, : len(s.frames)].permute(1, 0, 2, 3).float()
        preview = F.interpolate(preview, size=PREVIEW, mode="bilinear", antialias=True).round().clamp(0, 255)
        np.savez_compressed(
            output_path(args.out, s.id, "base"),
            z_enc=flatten(z_enc).numpy(),
            z_base=flatten(z[0].float().cpu()[:, :n_latent]).numpy(),
            video=preview.to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy(),
            prompt=s.prompt,
            guidance=np.array(args.guidance_base),
        )
        log.info("%s: encoder %s, base denoiser %s", s.id, tuple(z_enc.shape), n_latent)


def stage_action(args):
    samples = load_samples(os.path.join(args.out, "videos"))
    actions = action_inputs(samples)
    samples = pending(args.out, samples, "action", args.guidance_action)
    if not samples:
        return
    pipe = load_pipeline("robot/action-cond")
    for s in samples:
        first = to_model_video(s.frames[:1], SMALL, s.fit)[0, :, 0]
        act = actions[s.id][: len(s.frames) - 1]
        z, video = generate_action_chain(
            pipe, first, act, guidance=args.guidance_action, seed=args.seed, num_steps=args.num_steps
        )
        np.savez_compressed(
            output_path(args.out, s.id, "action"),
            z_action=flatten(z).numpy(),
            video=video.permute(1, 2, 3, 0).numpy(),
            actions=act,
            guidance=np.array(args.guidance_action),
        )
        log.info("%s: action denoiser %s", s.id, tuple(z.shape))


def action_inputs(samples) -> dict[str, np.ndarray]:
    """Bridge: the clip's own actions. PointMaze: ball displacement mapped onto the Bridge clips' step size."""
    actions = {s.id: bridge_actions(s.state, s.gripper) for s in samples if s.dataset == "bridge"}
    if not actions:
        return {s.id: np.zeros((len(s.frames) - 1, 7), np.float32) for s in samples}
    bridge = np.concatenate(list(actions.values()))
    bridge_step = float(np.median(np.linalg.norm(bridge[:, :3], axis=1)))
    gripper = float(np.median(bridge[:, 6]))
    maze = [s for s in samples if s.dataset == "maze"]
    if maze:
        moves = np.concatenate([np.linalg.norm(np.diff(s.pos, axis=0), axis=1) for s in maze])
        maze_step = float(np.median(moves[moves > 0])) if (moves > 0).any() else 1.0
        for s in maze:
            actions[s.id] = planar_actions(s.pos, bridge_step / maze_step, gripper)
    return actions


def output_path(out: str, sample_id: str, stage: str) -> str:
    os.makedirs(os.path.join(out, "cosmos"), exist_ok=True)
    return os.path.join(out, "cosmos", f"{sample_id}.{stage}.npz")


def pending(out: str, samples: list, stage: str, guidance: float) -> list:
    """The samples whose output of `stage` is missing or was made with another guidance."""
    todo = []
    for s in samples:
        if is_current(output_path(out, s.id, stage), guidance=guidance):
            log.info("%s: %s output up to date", s.id, stage)
        else:
            todo.append(s)
    return todo


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["select", "base", "action"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default=os.environ.get("DATA_DIR"))
    ap.add_argument("--maze", default=os.environ.get("MAZE_DIR"))
    ap.add_argument("--k", type=int, default=3, help="videos per dataset")
    ap.add_argument("--frames", type=int, default=49, help="frames per video, 1 + 4k")
    ap.add_argument("--bridge-pool", type=int, default=int(os.environ.get("N_CLIPS", 100)))
    ap.add_argument("--maze-stride", type=int, default=0, help="0: largest of 5..1 that fits")
    ap.add_argument("--reselect", action="store_true", help="pick new videos and delete outputs of the old ones")
    ap.add_argument("--num-steps", type=int, default=int(os.environ.get("NUM_STEPS", 35)))
    ap.add_argument("--guidance-base", type=float, default=3.0)
    ap.add_argument("--guidance-action", type=float, default=ACTION_GUIDANCE)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    {"select": stage_select, "base": stage_base, "action": stage_action}[args.stage](args)


if __name__ == "__main__":
    main()
