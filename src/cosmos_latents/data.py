"""Bridge (IRASim layout) and PointMaze (DINO-WM layout) data, and the video selection for the PCA comparison.

Bridge:     bridge/annotation/{train,val,test}/<id>.json, video path inside the json relative to bridge/
PointMaze:  point_maze/{states.pth, seq_lengths.pth, obses/episode_XXX.pth}
"""

from __future__ import annotations

import dataclasses
import glob
import json
import logging
import os

import numpy as np
import torch

from .video import read_video

log = logging.getLogger(__name__)

BRIDGE_PROMPT = (
    "A robot arm with a gripper manipulates objects on a table in a kitchen-like setting, "
    "fixed camera, natural lighting, realistic motion."
)
MAZE_PROMPT = "A small ball moves through a simple maze, seen from above. Fixed camera, plain rendered scene."


def bridge_video_path(root: str, meta: dict) -> str:
    vid = meta["videos"][0]
    return os.path.join(root, vid["video_path"] if isinstance(vid, dict) else vid)


def list_bridge(data_dir: str, n: int, seed: int = 0, split: str = "train") -> list[tuple[str, str]]:
    """`n` (video, annotation) pairs drawn with a fixed seed. `split="all"` draws from every split."""
    root = os.path.join(data_dir, "bridge")
    pattern = "*" if split == "all" else split
    annotations = sorted(glob.glob(os.path.join(root, "annotation*", pattern, "*.json")))
    if not annotations:
        raise FileNotFoundError(f"no annotation json under {root}/annotation*/{pattern}/")
    pick = np.random.default_rng(seed).choice(len(annotations), size=min(n, len(annotations)), replace=False)
    pairs = []
    for i in sorted(pick):
        with open(annotations[i]) as fh:
            video = bridge_video_path(root, json.load(fh))
        if not os.path.exists(video):
            raise FileNotFoundError(f"{annotations[i]}: {video} does not exist")
        pairs.append((video, annotations[i]))
    return pairs


def find_annotation(data_dir: str, clip_id: str) -> str | None:
    """Annotation of a clip id. Ids repeat across splits; the train split, which the experiments use, comes first."""
    root = os.path.join(data_dir, "bridge")
    hits = glob.glob(os.path.join(root, "annotation*", "train", f"{clip_id}.json")) or glob.glob(
        os.path.join(root, "annotation*", "*", f"{clip_id}.json")
    )
    return hits[0] if hits else None


def _torch_load(path: str):
    return torch.load(path, map_location="cpu", weights_only=False)


def maze_states(maze_dir: str) -> tuple[np.ndarray, np.ndarray]:
    """States [N, T_max, 4] (x, y, vx, vy) and episode lengths [N]."""
    for name in ("states.pth", "seq_lengths.pth", "obses"):
        if not os.path.exists(os.path.join(maze_dir, name)):
            raise FileNotFoundError(f"{os.path.join(maze_dir, name)} not found; set MAZE_DIR to the point_maze folder")
    states = _torch_load(os.path.join(maze_dir, "states.pth")).float().numpy()
    lengths = np.asarray(_torch_load(os.path.join(maze_dir, "seq_lengths.pth"))).astype(int).reshape(-1)
    return states, lengths


def maze_frames(maze_dir: str, episode: int) -> np.ndarray:
    """Rendered frames of one episode as uint8 [T, H, W, 3]."""
    x = _torch_load(os.path.join(maze_dir, "obses", f"episode_{episode:03d}.pth"))
    x = x.numpy() if torch.is_tensor(x) else np.asarray(x)
    if x.dtype != np.uint8:
        x = np.clip(np.rint(x * (255.0 if x.max() <= 1.0 else 1.0)), 0, 255).astype(np.uint8)
    if x.shape[-1] != 3 and x.shape[1] == 3:
        x = x.transpose(0, 2, 3, 1)
    return x


@dataclasses.dataclass
class Sample:
    """One video of the PCA comparison, with everything the later stages need."""

    id: str
    dataset: str  # "bridge" or "maze"
    source: str
    label: str
    frames: np.ndarray  # [T, H, W, 3] uint8, original size
    pos: np.ndarray  # [T, d] gripper xyz or ball xy
    prompt: str
    fit: str  # framing for the model: "crop" (Bridge) or "pad" (PointMaze)
    stride: int  # dataset steps between frames
    state: np.ndarray | None = None  # Bridge: [T, 6] xyz rpy
    gripper: np.ndarray | None = None  # Bridge: [T]

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez_compressed(path, **{k: np.asarray(v) for k, v in dataclasses.asdict(self).items() if v is not None})

    @classmethod
    def load(cls, path: str) -> Sample:
        with np.load(path) as f:
            x = {k: f[k] for k in f.files}
        if "set" in x:
            x["dataset"] = x.pop("set")
        fields = {f.name for f in dataclasses.fields(cls)}
        kw = {k: v for k, v in x.items() if k in fields}
        for k in ("id", "dataset", "source", "label", "prompt", "fit"):
            kw[k] = str(kw[k])
        kw["stride"] = int(kw["stride"])
        return cls(**kw)


def load_samples(directory: str) -> list[Sample]:
    files = sorted(glob.glob(os.path.join(directory, "*.npz")))
    if not files:
        raise FileNotFoundError(f"no samples in {directory}")
    return [Sample.load(f) for f in files]


def is_current(path: str, **settings) -> bool:
    """True if the .npz at `path` exists and stores every given setting with the same value. Outputs made with other
    or unrecorded settings count as missing, so they are computed again."""
    if not os.path.exists(path):
        return False
    with np.load(path) as f:
        return all(k in f.files and np.array_equal(f[k], np.asarray(v)) for k, v in settings.items())


def path_length(pos: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(pos, axis=0), axis=1).sum())


def select_bridge(data_dir: str, k: int, n_frames: int, pool: int = 100) -> list[Sample]:
    """The `k` clips with the most gripper travel over the first `n_frames`, from the experiments' clip list."""
    candidates = []
    for video, ann in list_bridge(data_dir, pool, seed=0, split="train"):
        with open(ann) as fh:
            meta = json.load(fh)
        state = np.asarray(meta["state"], dtype=np.float64)
        if len(state) >= n_frames and len(meta.get("continuous_gripper_state", [])) >= n_frames:
            candidates.append((path_length(state[:n_frames, :3]), video, ann, meta))
    candidates.sort(key=lambda c: -c[0])
    samples = []
    for _, video, ann, meta in candidates:
        frames = read_video(video)
        if len(frames) < n_frames:
            continue
        clip = os.path.splitext(os.path.basename(ann))[0]
        task = (meta.get("texts") or [""])[0].strip()
        state = np.asarray(meta["state"], np.float64)[:n_frames]
        samples.append(
            Sample(
                id=f"bridge_{len(samples) + 1}",
                dataset="bridge",
                source=clip,
                label=f"clip {clip}: {task}" if task else f"clip {clip}",
                frames=frames[:n_frames],
                pos=state[:, :3],
                prompt=f"{task} {BRIDGE_PROMPT}" if task else BRIDGE_PROMPT,
                fit="crop",
                stride=1,
                state=state,
                gripper=np.asarray(meta["continuous_gripper_state"], np.float64)[:n_frames],
            )
        )
        if len(samples) == k:
            break
    log.info("bridge: %d of %d clips have >= %d frames", len(candidates), pool, n_frames)
    if len(samples) < k and pool < 1000:
        return select_bridge(data_dir, k, n_frames, pool=1000)
    if len(samples) < k:
        raise ValueError(f"only {len(samples)} Bridge clips have >= {n_frames} frames")
    return samples


def select_maze(maze_dir: str, k: int, n_frames: int, stride: int = 0) -> list[Sample]:
    """The `k` episodes with the most ball travel. `stride` 0 picks the largest of 5 (the paper's frameskip) .. 1
    for which `k` episodes are long enough."""
    states, lengths = maze_states(maze_dir)

    def enough(s: int) -> bool:
        return (lengths >= 1 + (n_frames - 1) * s).sum() >= k

    if stride <= 0:
        stride = next((s for s in (5, 4, 3, 2, 1) if enough(s)), 0)
    if stride <= 0 or not enough(stride):
        raise ValueError(f"fewer than {k} PointMaze episodes have {n_frames} frames at stride {max(stride, 1)}")
    span = 1 + (n_frames - 1) * stride
    ok = np.where(lengths >= span)[0]
    travel = np.array([path_length(states[i, :span:stride, :2]) for i in ok])
    picked = ok[np.argsort(-travel)[:k]]
    log.info("maze: %d episodes, stride %d, picked %s", len(lengths), stride, [int(i) for i in picked])
    samples = []
    for j, ep in enumerate(picked, 1):
        frames = maze_frames(maze_dir, int(ep))[:span:stride]
        if len(frames) < n_frames:
            raise ValueError(f"episode {ep}: fewer frames on disk than seq_lengths says")
        samples.append(
            Sample(
                id=f"maze_{j}",
                dataset="maze",
                source=f"episode_{int(ep):03d}",
                label=f"episode {int(ep)}",
                frames=frames[:n_frames],
                pos=states[ep, :span:stride, :2].astype(np.float64),
                prompt=MAZE_PROMPT,
                fit="pad",
                stride=stride,
            )
        )
    return samples
