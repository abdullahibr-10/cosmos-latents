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
"""

import argparse
import csv
import logging
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from wall_select import ARENA, dot_positions, frames_of, load, per_trajectory

from cosmos_latents.dino import dino_features, load_dino
from cosmos_latents.figures import INK, INK2, MUTED, SURFACE, apply_style, save_figure
from cosmos_latents.metrics import mean_turn_angle
from cosmos_latents.pca import fit_view, project, variance_in_view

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


def draw(name: str, title: str, paths: list[dict], wall_x: float, door_y: float, out: str) -> list[dict]:
    """Original space and the DINOv2 view, one PCA fit on the frames of all paths in the figure."""
    mean, components, share = fit_view(np.concatenate([p["z"] for p in paths]))
    for p in paths:
        p["view"], p["components"] = project(p["z"], mean, components), components
    rows = path_rows(name, paths)

    apply_style()
    foot_h = 0.24 * len(rows) + 0.75  # inches for the legend and the note
    fig = plt.figure(figsize=(10.4, 5.3 + foot_h))
    grid = fig.add_gridspec(2, 2, height_ratios=[5.3, foot_h], hspace=0.12)
    left, right, foot = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :])
    foot.axis("off")
    left.set_title("Original space", pad=8)
    right.set_title("PCA of DINOv2 (ViT-S/14, CLS)", pad=8)
    left.imshow(np.where(walls(wall_x, door_y), 0.0, 1.0), cmap="gray", vmin=0, vmax=1, extent=(-0.5, 64.5, 64.5, -0.5))
    for j, (p, color) in enumerate(zip(paths, COLORS), 1):
        xy, v = p["xy"], p["view"]
        left.scatter(xy[:, 0], xy[:, 1], s=55, color=color, alpha=0.45, lw=0, zorder=3)
        right.plot(v[:, 0], v[:, 1], color=color, lw=1.6, alpha=0.9, marker="o", ms=3, zorder=3)
        for ax, a in ((left, xy), (right, v)):
            ax.plot(*a[0], marker="o", ms=8, mfc=SURFACE, mec=color, mew=1.8, zorder=5)
            ax.plot(*a[-1], marker="s", ms=7, color=color, mec=SURFACE, mew=1, zorder=5)
            ax.annotate(str(j), a[-1], xytext=(6, 4), textcoords="offset points", fontsize=9.5, color=INK, zorder=6)
    for ax in (left, right):
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.set_box_aspect(1)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(INK2)
    left.set_xlim(-0.5, 64.5)
    left.set_ylim(64.5, -0.5)
    right.set_aspect("equal", adjustable="datalim")
    right.set_xlabel(f"PC1 ({100 * share[0]:.0f}% of the variance)")
    right.set_ylabel(f"PC2 ({100 * share[1]:.0f}% of the variance)")

    handles = [plt.Line2D([], [], color=c, lw=2, marker="s", ms=6) for c in COLORS[: len(rows)]]
    labels = [
        f"{j}  {r['path']}: turn angle of the dot {r['dot_turn_angle_deg']:.0f}°, DINOv2 "
        f"{r['dino_turn_angle_deg']:.0f}° (in this view {r['dino_turn_angle_in_view_deg']:.0f}°, "
        f"{r['dino_variance_in_view_pct']:.0f}% of the path's variance)"
        for j, r in enumerate(rows, 1)
    ]
    foot.legend(handles, labels, loc="upper left", fontsize=8.5, handlelength=1.6, borderaxespad=0)
    foot.text(
        0.0,
        0.0,
        "Circle = first frame, square = last frame. Right: one PCA fit on the frames of all paths in the figure; "
        "nothing is moved, turned or scaled per path.\nTurn angle: mean angle between consecutive steps (0° straight, "
        "90° unrelated, over 90° partly turning back); for DINOv2 in the full 384-D space\nunless stated, as the 2-D "
        "view shows only part of each path.",
        color=MUTED,
        fontsize=8,
        va="bottom",
        transform=foot.transAxes,
    )
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, out, name)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.join(os.environ.get("DATA_DIR", ""), "wall_single"))
    ap.add_argument("--out", default=os.path.join(os.environ.get("RESULTS_DIR", "."), "wall"))
    ap.add_argument("--paths", nargs="+", default=SELECTED, metavar="ID:FIRST-LAST", help="dataset frames to draw")
    ap.add_argument("--frames", type=int, default=30, help="frames per rendered trajectory (the paper: 30)")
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
