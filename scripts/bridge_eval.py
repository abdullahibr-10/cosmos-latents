"""Bridge baseline, part 1: roll an action-conditioned Cosmos model over Bridge test episodes (GPU).

Each episode starts from its real frame 0. The model then gets the episode's real actions 12 at a time, and every next
chunk starts from the last frame it generated, as in NVIDIA's benchmark of robot/action-cond
(cosmos_predict2/_src/predict2/action/inference/inference.py, run through its ActionVideo2WorldInference): frames
resized to 256 x 320 with mediapy, guidance 0, 35 sampling steps, seed = index of the chunk's first action (plus
1000 x --seed), no text. Actions after the last full chunk are dropped, as in that script, so episodes need at least
13 frames.

The episodes are a fixed list (episode id, frames) in --episodes. If the file does not exist, --n episodes of the
IRASim test split (bridge/annotation/test) with at least 13 frames are drawn with --sample-seed and written there;
every model is then scored on the same list. --n 0 takes them all. --split train (or val) takes the episodes from
that split instead, for example to see whether a model scores better on episodes it was trained on.

The wrapper also draws a random fps per call from torch's global generator, which is seeded per episode from the
episode's place in the list (and --seed), so an episode gets the same rollout in any shard (--shard) and when a stopped
job is submitted again.

Per episode it writes <out>/seed<k>/<id>.npz, which scripts/bridge_metrics.py scores:
    chunks   [K, 13, 256, 320, 3] uint8  what the model returned per chunk (frame 0: its decoding of the start frame)
    gt       [1 + 12K, 256, 320, 3]       the real frames, resized like the start frame
    recon    [1 + 12K, 256, 320, 3]       the real frames through the model's VAE (encode, decode): the best case
    actions  [12K, 7]                     the actions given, as the model received them
and the settings. Episodes already written with the same checkpoint and seed are skipped, so a job can be resubmitted;
a file is written under a temporary name first, so a stopped job leaves no partial file.

    python scripts/bridge_eval.py --out $RESULTS_DIR/bridge/baseline/released                  # NVIDIA's checkpoint
    python scripts/bridge_eval.py --out $RESULTS_DIR/bridge/baseline/ours_016000 --checkpoint .../model_ema_bf16.pt
"""

import argparse
import csv
import glob
import json
import logging
import os
import time

import numpy as np
import torch

log = logging.getLogger("bridge_eval")

CHUNK = 12  # actions per call of robot/action-cond: 1 start frame + 12 new frames
RESOLUTION = (256, 320)  # (height, width), as in NVIDIA's benchmark command
RELEASED = "2B/robot/action-cond"
TRAIN_EXPERIMENT = "ac_reason_embeddings_rectified_flow_2b_256_320"  # the repo's Bridge post-training recipe


def _numeric(path: str):
    stem = os.path.splitext(os.path.basename(path))[0]
    return (0, int(stem), "") if stem.isdigit() else (1, 0, stem)


def annotation_path(data_dir: str, episode: str, split: str = "test") -> str:
    return os.path.join(data_dir, "bridge", "annotation", split, f"{episode}.json")


def draw_episodes(data_dir: str, n: int, seed: int, split: str = "test") -> list[tuple[str, int]]:
    """(episode id, frames) of `n` episodes of a split with at least one full chunk, drawn with a fixed seed (all if
    0)."""
    files = sorted(glob.glob(annotation_path(data_dir, "*", split)), key=_numeric)
    if not files:
        raise FileNotFoundError(f"no annotations in {os.path.dirname(annotation_path(data_dir, 'x', split))}")
    episodes = []
    for f in files:
        with open(f) as fh:
            frames = len(json.load(fh)["state"])
        if frames >= 1 + CHUNK:
            episodes.append((os.path.splitext(os.path.basename(f))[0], frames))
    log.info("%d of %d %s episodes have at least %d frames", len(episodes), len(files), split, 1 + CHUNK)
    if 0 < n < len(episodes):
        pick = np.random.default_rng(seed).choice(len(episodes), size=n, replace=False)
        episodes = [episodes[i] for i in sorted(pick)]
    return episodes


def episode_list(path: str, data_dir: str, n: int, seed: int, split: str = "test") -> list[str]:
    """The fixed episode list in `path`, written first if it does not exist."""
    if not os.path.exists(path):
        episodes = draw_episodes(data_dir, n, seed, split)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["episode", "frames"])
            w.writerows(episodes)
        log.info("wrote %d episodes to %s", len(episodes), path)
    with open(path, newline="") as fh:
        return [row["episode"] for row in csv.DictReader(fh)]


def load_model(checkpoint: str, experiment: str | None):
    """NVIDIA's benchmark wrapper around the model. `checkpoint`: "released" or a .pt file (EMA weights)."""
    from cosmos_predict2._src.predict2.action.inference.inference_pipeline import ActionVideo2WorldInference

    if checkpoint == "released":
        from cosmos_predict2.config import MODEL_CHECKPOINTS, MODEL_KEYS

        ckpt = MODEL_CHECKPOINTS[MODEL_KEYS[RELEASED]]
        experiment, path = ckpt.experiment, ckpt.s3.uri
    else:
        experiment, path = experiment or TRAIN_EXPERIMENT, os.path.abspath(checkpoint)
    log.info("model: %s from %s", experiment, path)
    return ActionVideo2WorldInference(experiment, path, "", context_parallel_size=1), experiment


def nvidia_actions(meta: dict) -> np.ndarray:
    """[T - 1, 7] actions from the episode's states, with the benchmark's function and defaults."""
    from cosmos_predict2._src.predict2.action.inference.inference import get_action_sequence_from_states

    return np.asarray(get_action_sequence_from_states(meta))


def read_frames(path: str) -> np.ndarray:
    import mediapy

    return np.asarray(mediapy.read_video(path))


def resize(frames: np.ndarray) -> np.ndarray:
    """[T, H, W, 3] uint8 -> [T, 256, 320, 3], with the benchmark's resize of the start frame (mediapy, Lanczos)."""
    import mediapy

    return np.stack([mediapy.resize_image(f, RESOLUTION) for f in frames])


@torch.no_grad()
def reconstruct(model, frames: np.ndarray) -> np.ndarray:
    """Real frames [T, H, W, 3] uint8 through the model's VAE, converted back as the benchmark converts its output."""
    x = torch.from_numpy(frames).permute(3, 0, 1, 2)[None].cuda().to(torch.bfloat16) / 127.5 - 1.0
    video = model.decode(model.encode(x))[0].float()
    return (torch.clamp((video + 1) / 2, 0, 1) * 255).to(torch.uint8).permute(1, 2, 3, 0).cpu().numpy()


def rollout(pipe, data_dir: str, episode: str, seed: int, recon: bool, split: str = "test") -> dict:
    with open(annotation_path(data_dir, episode, split)) as fh:
        meta = json.load(fh)
    video = meta["videos"][0]
    frames = read_frames(os.path.join(data_dir, "bridge", video["video_path"] if isinstance(video, dict) else video))
    actions = nvidia_actions(meta)
    k = min(len(actions), len(frames) - 1) // CHUNK
    if k == 0:
        raise ValueError(f"episode {episode}: {len(frames)} frames, {len(actions)} actions; needs {1 + CHUNK}")
    gt = resize(frames[: 1 + CHUNK * k])
    chunks, start, seeds = [], gt[0], []
    for c in range(k):
        i = c * CHUNK
        seeds.append(i + 1000 * seed)
        start, video = pipe.step_inference(img_array=start, action=actions[i : i + CHUNK], guidance=0, seed=seeds[-1])
        chunks.append(video)
    out = dict(chunks=np.stack(chunks), gt=gt, actions=actions[: CHUNK * k].astype(np.float32), seeds=np.array(seeds))
    if recon:
        out["recon"] = reconstruct(pipe.model, gt)
    return out


def done(path: str, settings: dict) -> bool:
    if not os.path.exists(path):
        return False
    try:
        with np.load(path) as f:
            return all(k in f.files and str(f[k]) == str(v) for k, v in settings.items())
    except Exception:  # a damaged file (zipfile.BadZipFile, EOFError, ...) is rolled out again
        return False


def save(path: str, **arrays) -> None:
    """np.savez_compressed into path through a temporary name, so that a stopped job leaves no partial file."""
    part = path + ".part"
    with open(part, "wb") as fh:
        np.savez_compressed(fh, **arrays)
    os.replace(part, path)


def torch_seed(episodes: list[str], episode: str, seed: int) -> int:
    """Seed of torch's global generator for an episode: its place in the whole list (from 1), plus 1000 x seed. Before,
    the place among the episodes still to do; the two are the same for a job that rolls out the whole list."""
    return 1000 * seed + episodes.index(episode) + 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    results = os.path.join(os.environ.get("RESULTS_DIR", "."), "bridge", "baseline")
    ap.add_argument("--out", required=True, help="folder of this model's rollouts, e.g. .../bridge/baseline/released")
    ap.add_argument("--checkpoint", default="released", help='"released" (NVIDIA\'s robot/action-cond) or a .pt file')
    ap.add_argument("--experiment", help=f"config of a .pt checkpoint (default {TRAIN_EXPERIMENT})")
    ap.add_argument("--data", default=os.environ.get("DATA_DIR", ""), help="folder with bridge/annotation/<split>")
    ap.add_argument("--split", default="test", choices=["test", "val", "train"], help="split of the episodes")
    ap.add_argument("--episodes", help="fixed episode list (default <split>_episodes_100.csv in the results)")
    ap.add_argument("--n", type=int, default=100, help="episodes to draw if --episodes does not exist (0: all)")
    ap.add_argument("--sample-seed", type=int, default=0, help="seed of that draw")
    ap.add_argument("--seed", type=int, default=0, help="sampling seed; 0 gives the benchmark's seeds")
    ap.add_argument("--shard", default="0/1", metavar="K/N", help="this process takes every N-th episode from K")
    ap.add_argument("--no-recon", action="store_true", help="skip the VAE reconstruction of the real frames")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    torch.set_grad_enabled(False)

    episodes_csv = args.episodes or os.path.join(results, f"{args.split}_episodes_100.csv")
    episodes = episode_list(episodes_csv, args.data, args.n, args.sample_seed, args.split)
    k, n = map(int, args.shard.split("/"))
    mine = episodes[k::n]
    out = os.path.join(args.out, f"seed{args.seed}")
    os.makedirs(out, exist_ok=True)
    settings = dict(checkpoint=args.checkpoint, seed=args.seed)
    if args.split != "test":  # rollouts of test episodes written before --split existed stay valid
        settings["split"] = args.split
    todo = [e for e in mine if args.overwrite or not done(os.path.join(out, f"{e}.npz"), settings)]
    log.info("%d episodes in this shard, %d to roll out into %s", len(mine), len(todo), out)
    if not todo:
        return
    pipe, experiment = load_model(args.checkpoint, args.experiment)
    for j, episode in enumerate(todo, 1):
        t = time.time()
        torch.manual_seed(torch_seed(episodes, episode, args.seed))  # the wrapper draws a random fps per call
        x = rollout(pipe, args.data, episode, args.seed, not args.no_recon, args.split)
        save(
            os.path.join(out, f"{episode}.npz"),
            **x,
            episode=episode,
            experiment=experiment,
            guidance=0,
            num_steps=35,
            **settings,
        )
        log.info("%d/%d episode %s: %d chunks in %.0f s", j, len(todo), episode, len(x["chunks"]), time.time() - t)


if __name__ == "__main__":
    main()
