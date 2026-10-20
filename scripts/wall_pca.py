"""Wall trajectories and their DINOv2 paths, laid out as Figure 1 of "Temporal Straightening for Latent Planning"
(CPU, a few minutes).

Each figure has two panels: the trajectories in the original space (the 65 x 65 arena), and the DINOv2 ViT-S/14 CLS
vector of every frame (the paper's preprocessing) on the first two principal components of the frames in the figure.
All paths of a figure share this one view, as in the paper; nothing is moved, turned or scaled per path, and no frame
is treated as a goal.

    wall_pca_rendered   three trajectories like the paper's: from the left room through the door to the right room
                        at constant speed, 30 frames each, drawn with the Wall renderer of the paper's code
                        (env/wall/envs/wall.py: Gaussian dot of std 1.7 px, black walls, resized to the frame size)
    wall_pca_dataset    the approved stretches of the Wall dataset, frames as stored

Before drawing, the renderer is checked against the stored frames: the selected frames are rendered again at the
measured dot positions, and the resize that matches them best is kept (the log prints the pixel error).

The turn angles are computed in the full 384-D space; the 2-D view keeps only part of each path, given as "variance
in view". Also writes wall_pca_numbers.csv, and wall_pca_features.npz with the positions and DINOv2 features of every
plotted frame (and of finer and full-length versions of the paths, for checks).

    python scripts/wall_pca.py --data $DATA_DIR/wall_single --out $RESULTS_DIR/wall

With --stages DIR the same two sets go through the Cosmos stages as well (jobs/wall_stages.sbatch runs all of it on a
GPU). The clips need 1 + 4k frames for the Cosmos encoder: --stage-frames for the drawn paths (49, so 13 latent
frames), and the longest 1 + 4k frames of each dataset stretch (17, so 5 latent frames). The script first writes the
clips as samples of scripts/pca_paths.py into DIR/videos; pca_paths.py base and action then add the Cosmos outputs;
a second run of this script draws one figure per set (original space, DINOv2 and the three Cosmos stages, each panel
with one PCA fit on its own points), the first, middle and last frame of the inputs and of the generated videos,
wall_stages_numbers.csv, and wall_stages_paths.npz with every path on all its principal components (a lossless copy).

    python scripts/wall_pca.py --stages $RESULTS_DIR/wall_stages --samples-only
    python scripts/pca_paths.py base --out $RESULTS_DIR/wall_stages
    python scripts/pca_paths.py action --out $RESULTS_DIR/wall_stages
    python scripts/wall_pca.py --stages $RESULTS_DIR/wall_stages
"""

import argparse
import csv
import glob
import logging
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from wall_select import ARENA, dot_positions, frames_of, load, per_trajectory

from cosmos_latents.comparison import load_paths
from cosmos_latents.data import Sample, load_samples
from cosmos_latents.dino import dino_features, load_dino
from cosmos_latents.figures import INK, INK2, MUTED, SURFACE, apply_style, save_figure
from cosmos_latents.metrics import mean_turn_angle
from cosmos_latents.pca import all_scores, fit_view, project, variance_in_view
from cosmos_latents.video import latent_frame_times, latent_length, usable_length

log = logging.getLogger("wall_pca")

# the four stretches approved for the Wall study (scripts/wall_select.py --show)
SELECTED = ["1751:0-18", "1443:0-18", "928:0-18", "984:23-41"]
# trajectories of the paper's Figure 1, read off its original-space panel: corners in arena pixels (x, y from the top)
RENDERED = {
    "top left to top right, through the door": [(9, 13), (32, 30), (56, 13)],
    "straight across, through the door": [(9, 30), (32, 30), (56, 30)],
    "bottom left to bottom right, through the door": [(9, 47), (32, 30), (56, 47)],
}
# the paper's Wall renderer (env/wall/envs/wall.py, DEFAULT_CFG in env/wall/wall_env_wrapper.py)
DOT_STD, BORDER, WALL_HALF, DOOR_SPACE = 1.7, 5, 3, 4
# categorical slots 1, 4, 6, 8 of the report palette: they pass the all-pairs check, with numbers as direct labels
COLORS = ["#2a78d6", "#eda100", "#008300", "#e34948"]
# the base model's text prompt for the Wall clips (it generates its own video from frame 0 and this text)
WALL_PROMPT = (
    "A small red dot moves from one room to the other through a door in a black wall, seen from above. "
    "Fixed camera, plain rendered scene."
)
STAGES = [
    ("dino", "DINOv2 (CLS)"),
    ("enc", "Cosmos encoder"),
    ("base", "Cosmos base denoiser"),
    ("action", "Cosmos action denoiser"),
]


def parse(items: list[str]) -> list[tuple[int, int, int]]:
    out = []
    for item in items:
        idx, span = item.split(":")
        first, last = (int(v) for v in span.split("-"))
        out.append((int(idx), first, last))
    return out


def along(corners: list[tuple[float, float]], n: int) -> np.ndarray:
    """n points [n, 2] at equal spacing along the polyline through `corners` (constant speed)."""
    c = np.asarray(corners, np.float64)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, c[:, 0]), np.interp(t, s, c[:, 1])], axis=1)


def walls(wall_x: float, door_y: float) -> np.ndarray:
    """[65, 65] bool, True on wall pixels: the wall with its door, and the 1-pixel border walls."""
    g = np.arange(ARENA)
    gx, gy = np.meshgrid(g, g, indexing="xy")
    w = (np.abs(gx - wall_x) <= WALL_HALF) & ~((door_y - DOOR_SPACE <= gy) & (gy <= door_y + DOOR_SPACE))
    w[:, BORDER - 1] = w[:, -BORDER] = w[BORDER - 1, :] = w[-BORDER, :] = True
    return w


def render(xy: np.ndarray, wall_x: float, door_y: float, size: int, mode: str) -> np.ndarray:
    """Frames [T, size, size, 3] uint8 of the dot at positions xy [T, 2], as DotWall draws them: white floor, black
    walls, a Gaussian dot (peak 1) that removes green and blue from the floor, then resized from 65 x 65."""
    wall = walls(wall_x, door_y)
    g = np.arange(ARENA, dtype=np.float64)
    gx, gy = np.meshgrid(g, g, indexing="xy")
    out = []
    for x, y in xy:
        dot = np.exp(-((gx - x) ** 2 + (gy - y) ** 2) / (2 * DOT_STD**2))
        red = (dot / dot.max() * 255).astype(np.uint8)  # torch .to(uint8) truncates as well
        img = np.full((3, ARENA, ARENA), 255, np.uint8)
        img[:, wall] = 0
        img[1][~wall] = 255 - red[~wall]
        img[2][~wall] = 255 - red[~wall]
        out.append(img)
    v = torch.from_numpy(np.stack(out)).float()
    v = F.interpolate(v, size=(size, size), mode=mode, **({"align_corners": False} if mode == "bilinear" else {}))
    return v.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).numpy()


def check_renderer(stored: list[np.ndarray], positions: list[np.ndarray], wall_x, door_y) -> tuple[str, float]:
    """The resize that reproduces the stored frames best, from the dot positions measured in them, and its mean
    absolute pixel error."""
    errors = {}
    for mode in ("bilinear", "nearest"):
        diff = [
            np.abs(render(xy, wall_x, door_y, v.shape[1], mode).astype(np.int16) - v.astype(np.int16)).mean()
            for v, xy in zip(stored, positions)
        ]
        errors[mode] = float(np.mean(diff))
    best = min(errors, key=errors.get)
    log.info(
        "renderer vs stored frames, mean absolute pixel error (0..255): %s; using %s",
        ", ".join(f"{m} {e:.2f}" for m, e in errors.items()),
        best,
    )
    if errors[best] > 8:
        log.warning("the rendered frames differ from the stored ones; the rendered figure is not like the dataset")
    return best, errors[best]


def path_rows(name: str, paths: list[dict]) -> list[dict]:
    return [
        {
            "figure": name,
            "path": p["label"],
            "points": len(p["z"]),
            "dot_turn_angle_deg": round(mean_turn_angle(p["xy"]), 1),
            "dino_turn_angle_deg": round(mean_turn_angle(p["z"]), 1),
            "dino_turn_angle_in_view_deg": round(mean_turn_angle(p["view"]), 1),
            "dino_variance_in_view_pct": round(100 * variance_in_view(p["z"], p["components"]), 1),
        }
        for p in paths
    ]


def plain(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.set_box_aspect(1)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(INK2)


def ends(ax, a: np.ndarray, color: str, number: int) -> None:
    """Circle on the first point, square on the last, and the path's number next to it."""
    ax.plot(*a[0], marker="o", ms=8, mfc=SURFACE, mec=color, mew=1.8, zorder=5)
    ax.plot(*a[-1], marker="s", ms=7, color=color, mec=SURFACE, mew=1, zorder=5)
    ax.annotate(str(number), a[-1], xytext=(6, 4), textcoords="offset points", fontsize=9.5, color=INK, zorder=6)


def arena_panel(ax, positions: list[np.ndarray], wall_x: float, door_y: float) -> None:
    """The arena with its walls and the dot's position in every frame of every path."""
    ax.set_title("Original space", pad=8)
    ax.imshow(np.where(walls(wall_x, door_y), 0.0, 1.0), cmap="gray", vmin=0, vmax=1, extent=(-0.5, 64.5, 64.5, -0.5))
    for j, (xy, color) in enumerate(zip(positions, COLORS), 1):
        ax.scatter(xy[:, 0], xy[:, 1], s=55, color=color, alpha=0.45, lw=0, zorder=3)
        ends(ax, xy, color, j)
    plain(ax)
    ax.set_xlim(-0.5, 64.5)
    ax.set_ylim(64.5, -0.5)


def view_panel(ax, views: list[np.ndarray]) -> None:
    """Paths in a 2-D view, joined in time order, at equal scale on both axes."""
    for j, (v, color) in enumerate(zip(views, COLORS), 1):
        ax.plot(v[:, 0], v[:, 1], color=color, lw=1.6, alpha=0.9, marker="o", ms=3, zorder=3)
        ends(ax, v, color, j)
    plain(ax)
    ax.set_aspect("equal", adjustable="datalim")


def footer(fig, grid_row, handles_n: int, labels: list[str], note: str) -> None:
    foot = fig.add_subplot(grid_row)
    foot.axis("off")
    handles = [plt.Line2D([], [], color=c, lw=2, marker="s", ms=6) for c in COLORS[:handles_n]]
    foot.legend(handles, labels, loc="upper left", fontsize=8.5, handlelength=1.6, borderaxespad=0)
    foot.text(0.0, 0.0, note, color=MUTED, fontsize=8, va="bottom", transform=foot.transAxes)


def draw(name: str, title: str, paths: list[dict], wall_x: float, door_y: float, out: str) -> list[dict]:
    """Original space and the DINOv2 view, one PCA fit on the frames of all paths in the figure."""
    mean, components, share = fit_view(np.concatenate([p["z"] for p in paths]))
    for p in paths:
        p["view"], p["components"] = project(p["z"], mean, components), components
    rows = path_rows(name, paths)

    apply_style()
    foot_h = 0.24 * len(rows) + 0.75  # inches for the legend and the note
    fig = plt.figure(figsize=(10.4, 5.3 + foot_h), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, height_ratios=[5.3, foot_h])
    left, right = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    arena_panel(left, [p["xy"] for p in paths], wall_x, door_y)
    right.set_title("PCA of DINOv2 (ViT-S/14, CLS)", pad=8)
    view_panel(right, [p["view"] for p in paths])
    right.set_xlabel(f"PC1 ({100 * share[0]:.0f}% of the variance)")
    right.set_ylabel(f"PC2 ({100 * share[1]:.0f}% of the variance)")
    labels = [
        f"{j}  {r['path']}: turn angle of the dot {r['dot_turn_angle_deg']:.0f}°, DINOv2 "
        f"{r['dino_turn_angle_deg']:.0f}° (in this view {r['dino_turn_angle_in_view_deg']:.0f}°, "
        f"{r['dino_variance_in_view_pct']:.0f}% of the path's variance)"
        for j, r in enumerate(rows, 1)
    ]
    note = (
        "Circle = first frame, square = last frame. Right: one PCA fit on the frames of all paths in the figure; "
        "nothing is moved, turned or scaled per path.\nTurn angle: mean angle between consecutive steps (0° straight, "
        "90° unrelated, over 90° partly turning back); for DINOv2 in the full 384-D space\nunless stated, as the 2-D "
        "view shows only part of each path."
    )
    footer(fig, grid[1, :], len(rows), labels, note)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
    save_figure(fig, out, name)
    return rows


def make_samples(args, wall_x: float, door_y: float) -> list[Sample]:
    """The drawn paths and the dataset stretches as clips for scripts/pca_paths.py, with 1 + 4k frames each."""
    if (args.stage_frames - 1) % 4:
        raise SystemExit("--stage-frames must be 1 + 4k")
    stored, measured, data = [], [], []
    for i, first, last in parse(args.paths):
        episode = frames_of(args.data, i)
        xy = dot_positions(episode)
        stored.append(episode[first : last + 1])
        measured.append(xy[first : last + 1])
        n = usable_length(last - first + 1)
        data.append((i, first, first + n - 1, episode[first : first + n], xy[first : first + n]))
    mode, _ = check_renderer(stored, measured, wall_x, door_y)
    size = stored[0].shape[1]
    common = dict(dataset="wall", prompt=WALL_PROMPT, fit="pad", stride=1)
    samples = []
    for k, (name, corners) in enumerate(RENDERED.items(), 1):
        xy = along(corners, args.stage_frames)
        frames = render(xy, wall_x, door_y, size, mode)
        samples.append(Sample(id=f"wall_drawn_{k}", source="drawn", label=name, frames=frames, pos=xy, **common))
    for k, (i, first, last, frames, xy) in enumerate(data, 1):
        label = f"trajectory {i}, frames {first} to {last}"
        samples.append(
            Sample(id=f"wall_data_{k}", source=f"episode_{i:03d}", label=label, frames=frames, pos=xy, **common)
        )
    return samples


def draw_stages(name, title, group, paths, wall_x, door_y, out, keep) -> list[dict]:
    """Original space, then DINOv2 and the three Cosmos stages, each on one PCA fit on its own points of all paths."""
    apply_style()
    foot_h = 0.22 * len(group) + 0.75
    fig = plt.figure(figsize=(17.5, 4.0 + foot_h), constrained_layout=True)
    grid = fig.add_gridspec(2, 1 + len(STAGES), height_ratios=[4.0, foot_h])
    axes = [fig.add_subplot(grid[0, c]) for c in range(1 + len(STAGES))]
    arena_panel(axes[0], [s.pos for s in group], wall_x, door_y)
    keep.update({f"{name}__pos__{j}": s.pos for j, s in enumerate(group, 1)})
    rows = []
    for ax, (key, label) in zip(axes[1:], STAGES):
        ax.set_title(label, pad=8)
        zs = [paths.get(s.id, {}).get(key) for s in group]
        if any(z is None for z in zs):
            plain(ax)
            ax.text(0.5, 0.5, "not computed", ha="center", va="center", color=MUTED, transform=ax.transAxes)
            continue
        mean, components, share = fit_view(np.concatenate(zs))
        views = [project(z, mean, components) for z in zs]
        view_panel(ax, views)
        keep[f"{name}__{key}__scores"] = all_scores(np.concatenate(zs))
        keep[f"{name}__{key}__points"] = np.array([len(z) for z in zs])
        mine = []
        for s, z, v in zip(group, zs, views):
            every4 = z[latent_frame_times(latent_length(len(z)))] if key == "dino" else None
            mine.append(
                {
                    "figure": name,
                    "path": s.label,
                    "stage": label,
                    "points": len(z),
                    "dot_turn_angle_deg": round(mean_turn_angle(s.pos), 1),
                    "turn_angle_deg": round(mean_turn_angle(z), 1),
                    "turn_angle_every_4th_frame_deg": "" if every4 is None else round(mean_turn_angle(every4), 1),
                    "turn_angle_without_first_point_deg": round(mean_turn_angle(z[1:]), 1),
                    "turn_angle_in_view_deg": round(mean_turn_angle(v), 1),
                    "variance_in_view_pct": round(100 * variance_in_view(z, components), 1),
                }
            )
        rows += mine
        angle = f"turn angle {np.mean([r['turn_angle_deg'] for r in mine]):.0f}°"
        if key == "dino":
            angle += f", every 4th frame {np.mean([r['turn_angle_every_4th_frame_deg'] for r in mine]):.0f}°"
        ax.set_xlabel(f"PC1 ({100 * share[0]:.0f}%)\n{angle}")
        ax.set_ylabel(f"PC2 ({100 * share[1]:.0f}%)")
    labels = [f"{j}  {s.label}: turn angle of the dot {mean_turn_angle(s.pos):.0f}°" for j, s in enumerate(group, 1)]
    note = (
        "Circle = first point, square = last point. Each panel has its own PCA, fit on its points of all paths; "
        "nothing is moved, turned or scaled per path. Turn angle: mean angle between consecutive steps in the full\n"
        "space (0° straight, 90° unrelated, over 90° partly turning back). DINOv2: one point per frame. Cosmos: one "
        "point per latent frame (frame 0, then 4 frames each); latent frame 0 encodes frame 0 alone.\nThe denoisers "
        "make their own video from frame 0: the base model with a text prompt, the action model with the dot's motion "
        "as arm motion; their paths need not follow the input."
    )
    footer(fig, grid[1, :], len(group), labels, note)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
    save_figure(fig, out, name)
    return rows


def draw_frames(name: str, title: str, group: list, cosmos_dir: str, out: str) -> None:
    """First, middle and last frame of each path: the input, and the videos the two denoisers generated from it."""
    sources = [("input", None), ("base denoiser", "base"), ("action denoiser", "action")]
    fig, axes = plt.subplots(len(group), 9, figsize=(14, 1.5 * len(group) + 0.9), squeeze=False)
    for r, s in enumerate(group):
        videos = {"input": s.frames}
        for label, stage in sources[1:]:
            f = os.path.join(cosmos_dir, f"{s.id}.{stage}.npz")
            if os.path.exists(f):
                with np.load(f) as x:
                    videos[label] = x["video"]
        times = [0, len(s.frames) // 2, len(s.frames) - 1]
        for c, (label, t) in enumerate((label, t) for label, _ in sources for t in times):
            ax = axes[r, c]
            v = videos.get(label)
            if v is not None and t < len(v):
                ax.imshow(v[t])
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(f"{label}\nframe {t}", fontsize=8)
            if c == 0:
                ax.set_ylabel(str(r + 1), rotation=0, labelpad=10, color=COLORS[r], fontsize=11)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, out, name, formats=("png",))


def stages(args, wall_x: float, door_y: float) -> None:
    """--stages: write the Wall clips for scripts/pca_paths.py, or draw the figures once its outputs exist."""
    vdir = os.path.join(args.stages, "videos")
    if args.reselect:
        for f in sum((glob.glob(os.path.join(args.stages, d, "wall_*")) for d in ("videos", "cosmos", "dino")), []):
            os.remove(f)
    if glob.glob(os.path.join(vdir, "wall_*.npz")):
        log.info("Wall clips already written in %s (--reselect writes them again)", vdir)
    else:
        for s in make_samples(args, wall_x, door_y):
            s.save(os.path.join(vdir, f"{s.id}.npz"))
            log.info("%s: %s, %d frames", s.id, s.label, len(s.frames))
    if args.samples_only:
        return
    samples = load_samples(vdir)
    paths = load_paths(args.stages, samples, args.device)
    keep, rows = {}, []
    sets = (
        ("wall_drawn", "Wall: three drawn trajectories"),
        ("wall_data", "Wall: the four selected dataset stretches"),
    )
    for prefix, title in sets:
        group = [s for s in samples if s.id.startswith(prefix + "_")]
        if not group:
            continue
        head = f"{title}, {len(group[0].frames)} frames each"
        rows += draw_stages(f"{prefix}_stages", head, group, paths, wall_x, door_y, args.stages, keep)
        draw_frames(
            f"{prefix}_frames",
            f"{title}: input and generated frames",
            group,
            os.path.join(args.stages, "cosmos"),
            args.stages,
        )
    np.savez_compressed(os.path.join(args.stages, "wall_stages_paths.npz"), **keep)
    with open(os.path.join(args.stages, "wall_stages_numbers.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    log.info(
        "\n %-18s %-24s %6s  %10s  %15s  %13s",
        "figure",
        "stage",
        "points",
        "turn angle",
        "without first",
        "in the view",
    )
    for (figure, stage), group in _groups(rows).items():
        log.info(
            " %-18s %-24s %6d  %9.1f°  %14.1f°  %12.1f°",
            figure,
            stage,
            group[0]["points"],
            np.mean([r["turn_angle_deg"] for r in group]),
            np.mean([r["turn_angle_without_first_point_deg"] for r in group]),
            np.mean([r["turn_angle_in_view_deg"] for r in group]),
        )
    log.info("figures and numbers in %s", args.stages)


def _groups(rows: list[dict]) -> dict:
    out: dict = {}
    for r in rows:
        out.setdefault((r["figure"], r["stage"]), []).append(r)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.join(os.environ.get("DATA_DIR", ""), "wall_single"))
    ap.add_argument("--out", default=os.path.join(os.environ.get("RESULTS_DIR", "."), "wall"))
    ap.add_argument("--paths", nargs="+", default=SELECTED, metavar="ID:FIRST-LAST", help="dataset frames to draw")
    ap.add_argument("--frames", type=int, default=30, help="frames per rendered trajectory (the paper: 30)")
    ap.add_argument("--stages", metavar="DIR", help="run the Wall clips through the Cosmos stages (see above)")
    ap.add_argument("--stage-frames", type=int, default=49, help="with --stages: frames per drawn path, 1 + 4k")
    ap.add_argument("--samples-only", action="store_true", help="with --stages: only write the clips")
    ap.add_argument("--reselect", action="store_true", help="with --stages: write the clips again, drop old outputs")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=8, help="CPU threads for DINOv2")
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(args.threads)

    selected = parse(args.paths)
    if len(selected) > len(COLORS):
        raise SystemExit(f"at most {len(COLORS)} paths fit in one figure")
    n = load(os.path.join(args.data, "states.pth")).shape[0]
    wall = per_trajectory(load(os.path.join(args.data, "wall_locations.pth")), n)
    door = per_trajectory(load(os.path.join(args.data, "door_locations.pth")), n)
    wall_x, door_y = float(wall[selected[0][0]]), float(door[selected[0][0]])
    if args.stages:
        stages(args, wall_x, door_y)
        return
    embed = load_dino(args.device)

    def dino(frames: np.ndarray) -> np.ndarray:
        return dino_features(frames, embed, args.device, args.batch)

    saved = {}
    dataset, stored, measured = [], [], []
    for i, first, last in selected:
        episode = frames_of(args.data, i)
        xy_all, z_all = dot_positions(episode), dino(episode)
        stored.append(episode[first : last + 1])
        measured.append(xy_all[first : last + 1])
        label = f"trajectory {i}, frames {first} to {last}"
        dataset.append({"label": label, "xy": xy_all[first : last + 1], "z": z_all[first : last + 1]})
        saved.update({f"dataset__{i}__xy_episode": xy_all, f"dataset__{i}__z_episode": z_all})
        saved.update({f"dataset__{i}__span": np.array([first, last])})
    mode, error = check_renderer(stored, measured, wall_x, door_y)
    saved.update({"render_mode": np.array(mode), "render_error": np.array(error)})
    size = stored[0].shape[1]

    rendered = []
    for k, (name, corners) in enumerate(RENDERED.items()):
        xy, fine = along(corners, args.frames), along(corners, 2 * args.frames)
        rendered.append({"label": name, "xy": xy, "z": dino(render(xy, wall_x, door_y, size, mode))})
        saved.update(
            {f"rendered__{k}__xy": xy, f"rendered__{k}__z": rendered[-1]["z"], f"rendered__{k}__xy_fine": fine}
        )
        saved[f"rendered__{k}__z_fine"] = dino(render(fine, wall_x, door_y, size, mode))
    rows = draw(
        "wall_pca_rendered",
        f"Wall: three trajectories through the door, {args.frames} frames each, rendered as in the dataset",
        rendered,
        wall_x,
        door_y,
        args.out,
    )
    rows += draw(
        "wall_pca_dataset", "Wall: the four selected stretches of the dataset", dataset, wall_x, door_y, args.out
    )
    np.savez_compressed(os.path.join(args.out, "wall_pca_features.npz"), **saved)
    with open(os.path.join(args.out, "wall_pca_numbers.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    log.info("\n %-18s %-46s  turn angle: dot  DINOv2  in the view   variance in view", "figure", "path")
    for r in rows:
        log.info(
            " %-18s %-46s %16.1f°  %6.1f°  %10.1f°  %16.1f%%",
            r["figure"],
            r["path"],
            r["dot_turn_angle_deg"],
            r["dino_turn_angle_deg"],
            r["dino_turn_angle_in_view_deg"],
            r["dino_variance_in_view_pct"],
        )
    log.info("figures wall_pca_rendered.png, wall_pca_dataset.png and numbers in %s", args.out)


if __name__ == "__main__":
    main()
