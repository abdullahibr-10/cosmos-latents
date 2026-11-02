"""Exp 2 and Exp 3: denoiser output for Bridge clips, conditioned on the start of the real clip.

    Exp 2   --model 2B/post-trained     frame 0 + the clip's instruction text
    Exp 3   --model robot/action-cond   frame 0 + the clip's real actions
    --checkpoint PATH with --model robot/action-cond: the same as Exp 3 with the EMA weights (a model_ema_bf16.pt
    that jobs/jupiter_eval.sbatch converted) of one of our Bridge training runs, for the angles of a checkpoint

Per clip: z_real [Tl_real, D] (encoder output of the real clip), z_gen [Tl, D] (denoiser output, conditioning frames
included), x0_steps [S, Tl, D] (the denoiser's clean-latent estimate at S sampling steps, float16) with their noise
levels `sigmas`, and the robot state. The models generate a fixed length (93 / 13 frames); Bridge clips are often
shorter, so real and generated latents are compared on the frames both have. Clips whose output exists with the same
guidance are skipped.

    python scripts/exp_denoiser.py --model 2B/post-trained --out $RESULTS_DIR/exp2 --n 100
    python scripts/exp_denoiser.py --model robot/action-cond --out $RESULTS_DIR/exp3 --n 100
    python scripts/exp_denoiser.py --model robot/action-cond --checkpoint .../iter_000020000/model_ema_bf16.pt --out ...
"""

import argparse
import json
import logging
import os

import numpy as np
import torch

from cosmos_latents.cosmos import (
    ACTION_GUIDANCE,
    X0Recorder,
    action_video,
    bridge_actions,
    condition_video,
    encode,
    flatten,
    generate,
    load_pipeline,
    pixel_frames,
)
from cosmos_latents.data import BRIDGE_PROMPT, is_current, list_bridge
from cosmos_latents.video import read_video, to_model_video, usable_length

log = logging.getLogger("exp_denoiser")


def prompt_for(meta: dict, mode: str) -> str:
    task = (meta.get("texts") or [""])[0].strip()
    if mode == "task":
        return f"{task} {BRIDGE_PROMPT}" if task else BRIDGE_PROMPT
    if mode == "generic":
        return BRIDGE_PROMPT
    return mode


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=["2B/post-trained", "2B/pre-trained", "robot/action-cond"])
    ap.add_argument("--checkpoint", default=None, help="a .pt of EMA weights from our training instead of --model's")
    ap.add_argument("--experiment", default=None, help="config of --checkpoint (default: the training recipe)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=int(os.environ.get("N_CLIPS", 100)))
    ap.add_argument("--split", default="train", choices=["train", "val", "test", "all"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default=os.environ.get("DATA_DIR"))
    ap.add_argument("--num-steps", type=int, default=int(os.environ.get("NUM_STEPS", 35)))
    ap.add_argument("--guidance", type=float, default=None, help="default: 0 (action), 3 (base)")
    ap.add_argument(
        "--record-every", type=int, default=None, help="keep every k-th x0 estimate; default 1 (action), 5 (base)"
    )
    ap.add_argument("--prompt", default="task", help="base model: 'task', 'generic', '' or a literal prompt")
    ap.add_argument("--n-cond-latent", type=int, default=1, help="conditioning latent frames (base model: 1 or 2)")
    ap.add_argument(
        "--resolution", default=None, help="H,W or 'none' (the model's own); default 256,320 (action), own (base)"
    )
    ap.add_argument("--shard", default=None, help="k/n: every n-th clip starting at k, for parallel jobs")
    ap.add_argument("--keep-text-encoder", action="store_true", help="keep the 7B text encoder on the GPU")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    is_action = "action" in args.model
    if args.checkpoint and not is_action:
        ap.error("--checkpoint is for --model robot/action-cond")
    guidance = args.guidance if args.guidance is not None else (ACTION_GUIDANCE if is_action else 3.0)
    checkpoint = os.path.abspath(args.checkpoint) if args.checkpoint else "released"
    current = dict(guidance=guidance)  # outputs of the released model made before --checkpoint existed stay valid
    if args.checkpoint:
        current["checkpoint"] = checkpoint

    def output_for(ann: str) -> str:
        return os.path.join(args.out, os.path.splitext(os.path.basename(ann))[0] + ".npz")

    pairs = list_bridge(args.data, args.n, seed=args.seed, split=args.split)
    if args.shard:
        k, n_shards = (int(v) for v in args.shard.split("/"))
        pairs = pairs[k::n_shards]
    total = len(pairs)
    pairs = [(v, a) for v, a in pairs if not is_current(output_for(a), **current)]
    log.info("%s (%s): %d of %d clips up to date", args.model, checkpoint, total - len(pairs), total)
    if not pairs:
        return

    pipe = load_pipeline(args.model, args.checkpoint, args.experiment)
    model = pipe.model
    n_pix = pixel_frames(model)
    if not args.resolution:
        res = (256, 320) if is_action else tuple(model.get_video_height_width())
    elif args.resolution == "none":
        res = tuple(model.get_video_height_width())
    else:
        res = tuple(int(x) for x in args.resolution.split(","))
    log.info("%s: %d frames per sample at %s, guidance %s", args.model, n_pix, res, guidance)

    recorder = X0Recorder(every=args.record_every or (1 if is_action else 5))
    n_cond_pix = 4 * (args.n_cond_latent - 1) + 1

    for i, (video_path, ann) in enumerate(pairs, 1):
        name = os.path.splitext(os.path.basename(ann))[0]
        out = output_for(ann)
        frames = read_video(video_path)
        with open(ann) as fh:
            meta = json.load(fh)
        n_avail = min(len(frames), len(meta["state"]))
        if n_avail < max(n_cond_pix, 5):
            log.info("skip %s: %d usable frames", name, n_avail)
            continue
        t_real = min(usable_length(n_avail), n_pix)
        real = to_model_video(frames[:t_real], res)
        z_real = encode(model, real)[0]

        if is_action:
            actions = bridge_actions(meta["state"], meta["continuous_gripper_state"])[: n_pix - 1]
            actions = np.concatenate([actions, np.zeros((n_pix - 1 - len(actions), 7), np.float32)])
            video, action, prompt = action_video(real[0, :, 0], n_pix), torch.from_numpy(actions), ""
        else:
            video, action, prompt = condition_video(real[:, :, :n_cond_pix], n_pix), None, prompt_for(meta, args.prompt)

        recorder.attach(model)
        try:
            z_gen = generate(
                pipe,
                video,
                prompt,
                action=action,
                n_cond_latent=args.n_cond_latent,
                guidance=guidance,
                seed=args.seed,
                num_steps=args.num_steps,
                offload_text_encoder=not args.keep_text_encoder,
            )
        finally:
            recorder.detach(model)
        z_gen = z_gen[0].float().cpu()
        x0_steps = np.stack([flatten(x[0]).numpy() for x in recorder.x0s]) if recorder.x0s else np.zeros(0)
        os.makedirs(args.out, exist_ok=True)
        np.savez_compressed(
            out,
            z_real=flatten(z_real).numpy(),
            z_gen=flatten(z_gen).numpy(),
            x0_steps=x0_steps,
            sigmas=np.array(recorder.sigmas),
            n_cond=np.array(args.n_cond_latent),
            prompt=prompt,
            state=np.asarray(meta["state"])[:t_real],
            gripper=np.asarray(meta["continuous_gripper_state"])[:t_real],
            latent_shape=np.array(z_gen.shape),
            n_frames=np.array(n_pix),
            n_frames_real=np.array(t_real),
            guidance=np.array(guidance),
            checkpoint=checkpoint,
        )
        log.info(
            "[%d/%d] %s: real %s, generated %s, %d steps recorded",
            i,
            len(pairs),
            name,
            tuple(z_real.shape),
            tuple(z_gen.shape),
            len(recorder.x0s),
        )


if __name__ == "__main__":
    main()
