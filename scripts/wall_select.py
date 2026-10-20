"""Find clean left-to-right stretches in the Wall (two-room) dataset of DINO-WM (CPU).

The dataset is DINO-WM's wall_single, re-hosted unchanged as facebook/jepa-wms wall/wall_single.zip. An agent (a red
dot) moves in a 65 x 65 arena split by a vertical wall with one door:

    obses/episode_XXX.pth          the rendered frames of trajectory XXX (51 frames of 224 x 224)
    states.pth          [N, T, 2]  stored positions (x = image column, y = image row), 50 per trajectory
    actions.pth         [N, T, 2]  the actions
    wall_locations.pth  [N, T]     x of the wall's centre
    door_locations.pth  [N, T]     y of the door's centre

The stored positions follow the summed actions, but the dot in the frames moves about twice as far per step and can
take another route (check with --check). DINOv2 only sees the frames, so by default the agent's position is measured
in every frame from the centre of the red dot (cached in <out>/frame_positions.npz after the first run).

A stretch of frames counts as clean when it starts deep in the left room and ends deep in the right room (--margin from
the wall), crosses the wall once through the door, keeps --border away from the outer border, moves right at almost
every step, never steps back, does not stall, and follows the shortest route through the door: nearly as short
(--min-efficiency) and never far from it (--max-deviation). For every trajectory the longest clean stretch is kept (at
least --min-steps frames, or exactly --window). The ranking goes to <out>/wall_candidates.csv, and the best k are
drawn on the arena next to their frames in <out>/wall_candidates.png.

    python scripts/wall_select.py --data $DATA_DIR/wall_single --out $RESULTS_DIR/wall/select --k 3
    python scripts/wall_select.py ... --check 1392 567     # stored positions vs the dot in the frames
"""

import argparse
import csv
import io
import logging
import os
import zipfile
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import torch

log = logging.getLogger("wall_select")

# DINO-WM's Wall environment (env/wall/wall_env_wrapper.py): 65 x 65 arena, wall 6 px wide, door 2 x 4 px high
ARENA = 65
WALL_HALF_WIDTH = 3.0
DOOR_HALF_HEIGHT = 4.0
INSIDE = (4.0, 60.0)  # the agent's positions stay between the border walls


def load(path: str):
    return torch.load(path, map_location="cpu", weights_only=False)


def per_trajectory(a, n: int) -> np.ndarray:
    """wall_locations / door_locations stored per trajectory or per step -> one value per trajectory."""
    return np.asarray(a, dtype=np.float64).reshape(n, -1)[:, 0]


def frames_of(data: str, idx: int) -> np.ndarray:
    """Frames of one trajectory as [T, H, W, 3] uint8, whatever layout the file uses."""
    v = load(os.path.join(data, "obses", f"episode_{idx:03d}.pth"))
    v = v.numpy() if isinstance(v, torch.Tensor) else np.asarray(v)
    if v.ndim == 4 and v.shape[1] in (1, 3) and v.shape[-1] not in (1, 3):
        v = v.transpose(0, 2, 3, 1)
    if v.dtype != np.uint8:
        v = np.clip(v * (255.0 if v.max() <= 1.5 else 1.0), 0, 255).astype(np.uint8)
    return np.repeat(v, 3, axis=-1) if v.shape[-1] == 1 else v


def dot_positions(frames: np.ndarray, stride: int = 2) -> np.ndarray:
    """The agent's position in each frame, from the centre of the red dot: [T, 2] in arena pixels (x, y).

    The arena is rendered at 65 x 65 (pixel index = position) and resized to the stored size, so a pixel column c of a
    frame W wide sits at x = (c + 0.5) * 65 / W - 0.5.
    """
    h, w = frames.shape[1:3]
    f = frames[:, ::stride, ::stride].astype(np.float32)
    red = np.clip(f[..., 0] - 0.5 * (f[..., 1] + f[..., 2]), 0, None)
    red = np.where(red > 0.5 * red.max(axis=(1, 2), keepdims=True), red, 0)
    rows, cols = np.meshgrid(np.arange(0, h, stride), np.arange(0, w, stride), indexing="ij")
    mass = red.sum(axis=(1, 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        c = (red * cols).sum(axis=(1, 2)) / mass
        r = (red * rows).sum(axis=(1, 2)) / mass
    xy = np.stack([(c + 0.5) * ARENA / w - 0.5, (r + 0.5) * ARENA / h - 0.5], axis=1)
    for t in range(1, len(xy)):  # a frame without a visible dot keeps the previous position
        if not np.isfinite(xy[t]).all():
            xy[t] = xy[t - 1]
    return xy


def _positions_job(job: tuple[str, int]) -> np.ndarray:
    torch.set_num_threads(1)
    return dot_positions(frames_of(*job))


def frame_positions(data: str, n: int, out: str, workers: int) -> np.ndarray:
    """[N, T, 2] positions of the dot in every frame of every trajectory, cached in <out>/frame_positions.npz."""
    cache = os.path.join(out, "frame_positions.npz")
    if os.path.exists(cache):
        with np.load(cache) as f:
            if f["xy"].shape[0] == n:
                log.info("frame positions from %s", cache)
                return f["xy"]
    log.info("measuring the dot in the frames of %d trajectories with %d processes", n, workers)
    xy = []
    with ProcessPoolExecutor(workers) as pool:
        for i, p in enumerate(pool.map(_positions_job, [(data, i) for i in range(n)], chunksize=8), 1):
            xy.append(p)
            if i % 200 == 0 or i == n:
                log.info("  %d / %d", i, n)
    xy = np.stack(xy)
    np.savez_compressed(cache, xy=xy)
    return xy


def shortest_through_door(p0, p1, wall_x, door_y, door_half, n=41) -> tuple[float, np.ndarray]:
    """The shortest route from p0 to p1 that crosses the wall line inside the door: its length and its corner."""
    yd = np.linspace(door_y - door_half, door_y + door_half, n)
    d = np.hypot(wall_x - p0[0], yd - p0[1]) + np.hypot(p1[0] - wall_x, p1[1] - yd)
    i = int(d.argmin())
    return float(d[i]), np.array([wall_x, yd[i]])


def distance_to_route(xy: np.ndarray, route: list[np.ndarray]) -> np.ndarray:
    """Distance of every point to the polyline `route`."""
    best = np.full(len(xy), np.inf)
    for a, b in zip(route[:-1], route[1:]):
        ab = b - a
        t = np.clip(((xy - a) @ ab) / max(float(ab @ ab), 1e-12), 0, 1)
        best = np.minimum(best, np.linalg.norm(xy - (a + t[:, None] * ab), axis=1))
    return best


def score(xy: np.ndarray, wall_x: float, door_y: float, margin: float, border: float = 0.5) -> dict:
    x, y = xy[:, 0], xy[:, 1]
    left_face, right_face = wall_x - WALL_HALF_WIDTH, wall_x + WALL_HALF_WIDTH
    side = np.sign(x - wall_x)
    side = side[side != 0]
    crossings = int((np.diff(side) != 0).sum()) if len(side) else 0

    steps = np.diff(xy, axis=0)
    step_len = np.linalg.norm(steps, axis=1)
    length = float(step_len.sum())
    typical = float(np.median(step_len[step_len > 0])) if (step_len > 0).any() else 0.0
    moving = step_len > 0.1 * typical if typical > 0 else np.zeros(len(step_len), bool)
    rightward = float((steps[moving, 0] > 0).mean()) if moving.any() else 0.0
    backtrack = float(np.max(np.maximum.accumulate(x) - x))

    in_wall = (x >= left_face) & (x <= right_face)
    through_door = bool(np.all(np.abs(y[in_wall] - door_y) <= DOOR_HALF_HEIGHT + 1.0)) if in_wall.any() else None

    touches_border = bool((xy <= INSIDE[0] + border).any() or (xy >= INSIDE[1] - border).any())
    starts_left = bool(x[0] <= left_face - margin)
    ends_right = bool(x[-1] >= right_face + margin)
    if crossings and starts_left and ends_right:
        shortest, corner = shortest_through_door(xy[0], xy[-1], wall_x, door_y, DOOR_HALF_HEIGHT)
        route = [xy[0], corner, xy[-1]]
    else:
        shortest, route = float(np.hypot(*(xy[-1] - xy[0]))), [xy[0], xy[-1]]
    efficiency = shortest / max(length, 1e-9)
    deviation = float(distance_to_route(xy, route).max())
    return dict(
        start_x=float(x[0]),
        start_y=float(y[0]),
        end_x=float(x[-1]),
        end_y=float(y[-1]),
        x_travel=float(x[-1] - x[0]),
        starts_left=starts_left,
        ends_right=ends_right,
        crossings=crossings,
        through_door=through_door,
        touches_border=touches_border,
        rightward=rightward,
        backtrack=backtrack,
        stalled=float(1 - moving.mean()) if len(moving) else 1.0,
        efficiency=float(efficiency),
        deviation=deviation,
    )


def crosses(r: dict) -> bool:
    return r["starts_left"] and r["ends_right"] and r["crossings"] == 1 and r["through_door"] is not False


def is_clean(r: dict, args) -> bool:
    return bool(
        crosses(r)
        and not r["touches_border"]
        and r["rightward"] >= args.min_rightward
        and r["backtrack"] <= args.max_backtrack
        and r["efficiency"] >= args.min_efficiency
        and r["deviation"] <= args.max_deviation
        and r["stalled"] <= args.max_stalled
        and goes(r, args)
    )


def goes(r: dict, args) -> bool:
    """--direction: up = towards the top of the image (y falls), down = towards the bottom (y rises)."""
    rise = r["start_y"] - r["end_y"]
    if args.direction == "up":
        return rise >= args.min_rise
    if args.direction == "down":
        return -rise >= args.min_rise
    return True


def best_stretch(xy: np.ndarray, wall_x: float, door_y: float, args) -> dict:
    """The best stretch of one trajectory: the longest clean one of at least --min-steps steps (or exactly --window
    steps), else the best crossing, else the whole trajectory."""
    n = len(xy)
    lengths = [min(args.window, n)] if args.window else range(n, min(args.min_steps, n) - 1, -1)
    left, right = wall_x - WALL_HALF_WIDTH - args.margin, wall_x + WALL_HALF_WIDTH + args.margin
    best = None
    for length in lengths:
        for s in range(n - length + 1):
            if xy[s, 0] > left or xy[s + length - 1, 0] < right:
                continue  # cannot go from the left room to the right room
            r = score(xy[s : s + length], wall_x, door_y, args.margin, args.border)
            r.update(first_step=s, steps=length, crosses=crosses(r), clean=is_clean(r, args))
            key = (r["clean"], r["crosses"], r["steps"] if r["clean"] else 0, r["efficiency"], r["x_travel"])
            if best is None or key > best[0]:
                best = (key, r)
        if best is not None and best[1]["clean"]:
            break  # lengths go down, so this is the longest clean stretch
    if best is None:
        r = score(xy, wall_x, door_y, args.margin, args.border)
        r.update(first_step=0, steps=n, crosses=False, clean=False)
        return r
    return best[1]


def orientation(xy_all: np.ndarray, wall: np.ndarray, door: np.ndarray) -> tuple[int, int]:
    """Which state entries are (x, y): the order in which wall crossings pass through the door."""
    best, best_hits = (0, 1), -1
    for ix, iy in ((0, 1), (1, 0)):
        hits = 0
        for xy, w, d in zip(xy_all[:, :, [ix, iy]], wall, door):
            inside = np.abs(xy[:, 0] - w) <= WALL_HALF_WIDTH
            if inside.any() and (np.sign(xy[0, 0] - w) != np.sign(xy[-1, 0] - w)):
                hits += int(np.all(np.abs(xy[inside, 1] - d) <= DOOR_HALF_HEIGHT + 1.0))
        log.info("state entries (%d, %d) as (x, y): %d wall crossings pass through the door", ix, iy, hits)
        if hits > best_hits:
            best, best_hits = (ix, iy), hits
    return best


def check_frames(data: str, idx: int, xy: np.ndarray, actions: np.ndarray) -> None:
    """Print the stored position, the dot seen in the frame and start + summed actions side by side."""
    v = frames_of(data, idx)
    seen = dot_positions(v)
    planned = xy[0] + np.concatenate([np.zeros((1, 2)), np.cumsum(actions, axis=0)])
    log.info("\ntrajectory %d: %d states, %d frames of %s, %d actions", idx, len(xy), len(v), v.shape[1:], len(actions))
    log.info("  step   state (x, y)    frame dot (x, y)   start + summed actions")
    for t in range(0, max(len(xy), len(v)), 5):
        cells = [f"({a[t, 0]:5.1f}, {a[t, 1]:5.1f})" if t < len(a) else " " * 14 for a in (xy, seen, planned)]
        log.info("  %4d   %s   %s     %s", t, *cells)
    n = min(len(xy), len(seen))
    log.info("  mean distance state to frame dot: %.2f px", float(np.linalg.norm(xy[:n] - seen[:n], axis=1).mean()))


def mean_turn_angle(xy: np.ndarray) -> float:
    """Mean angle (degrees) between consecutive steps of a path."""
    v = np.diff(xy, axis=0)
    v = v[np.linalg.norm(v, axis=1) > 1e-9]
    cos = (v[:-1] * v[1:]).sum(1) / (np.linalg.norm(v[:-1], axis=1) * np.linalg.norm(v[1:], axis=1))
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))).mean()) if len(cos) else float("nan")


def animate(rows: list[dict], data: str, out: str, name: str) -> None:
    """The chosen stretches side by side as an animated GIF, one frame per step."""
    from matplotlib.animation import FuncAnimation, PillowWriter

    clips = [frames_of(data, r["trajectory"])[r["first_step"] : r["first_step"] + r["steps"]] for r in rows]
    fig, axes = plt.subplots(1, len(clips), figsize=(2.6 * len(clips), 3.0), squeeze=False)
    images = []
    for ax, clip, r in zip(axes[0], clips, rows):
        images.append(ax.imshow(clip[0]))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"trajectory {r['trajectory']}", fontsize=9)
    label = fig.text(0.5, 0.02, "", ha="center", fontsize=9)

    def update(t):
        for im, clip in zip(images, clips):
            im.set_data(clip[min(t, len(clip) - 1)])
        label.set_text(f"step {t} of {max(len(c) for c in clips) - 1}")
        return images

    anim = FuncAnimation(fig, update, frames=max(len(c) for c in clips), interval=250)
    anim.save(os.path.join(out, f"{name}.gif"), writer=PillowWriter(fps=4))
    plt.close(fig)


def draw(rows: list[dict], xy_all, data: str, out: str, name: str = "wall_candidates") -> None:
    k = len(rows)
    shown = 5
    fig = plt.figure(figsize=(3.2 + 1.6 * shown, 2.0 * max(k, 2)))
    grid = fig.add_gridspec(k, 1 + shown, width_ratios=[2.0] + [1] * shown, wspace=0.06, hspace=0.25)
    ax = fig.add_subplot(grid[:, 0])
    w, d = rows[0]["wall_x"], rows[0]["door_y"]
    for y0, y1 in ((0, d - DOOR_HALF_HEIGHT), (d + DOOR_HALF_HEIGHT, ARENA - 1)):
        ax.add_patch(plt.Rectangle((w - WALL_HALF_WIDTH, y0), 2 * WALL_HALF_WIDTH, y1 - y0, color="0.75", lw=0))
    colors = plt.cm.tab10.colors
    for j, r in enumerate(rows):
        s, e = r["first_step"], r["first_step"] + r["steps"]
        xy = xy_all[r["trajectory"]][s:e]
        label = f"{j + 1}: trajectory {r['trajectory']}, steps {s} to {e - 1}"
        ax.plot(xy[:, 0], xy[:, 1], "-", color=colors[j], lw=1.6, label=label)
        ax.plot(*xy[0], "o", color=colors[j], ms=7, mfc="white", mew=1.8)
        ax.plot(*xy[-1], "s", color=colors[j], ms=6)
    ax.set_xlim(0, ARENA - 1)
    ax.set_ylim(ARENA - 1, 0)  # image rows grow downwards
    ax.set_aspect("equal")
    ax.set_title("agent position (circle: start, square: end)", fontsize=9)
    ax.legend(fontsize=6.5, loc="lower left")
    for j, r in enumerate(rows):
        try:
            v = frames_of(data, r["trajectory"])
        except FileNotFoundError:
            log.warning("no frames for trajectory %d", r["trajectory"])
            continue
        ts = np.linspace(r["first_step"], r["first_step"] + r["steps"] - 1, shown).round().astype(int)
        for c, t in enumerate(ts):
            a = fig.add_subplot(grid[j, 1 + c])
            a.imshow(v[t])
            a.set_xticks([])
            a.set_yticks([])
            a.set_title(f"step {t}", fontsize=7)
            if c == 0:
                a.set_ylabel(f"{j + 1}", color=colors[j], fontsize=10, rotation=0, labelpad=10)
    fig.savefig(os.path.join(out, f"{name}.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def show(args, xy_all, wall, door) -> None:
    """Figure, animation and numbers for hand-picked stretches, e.g. --show 1751:0-18 1443:0-18 928:0-18."""
    rows = []
    for item in args.show:
        idx, span = item.split(":")
        i, (first, last) = int(idx), (int(v) for v in span.split("-"))
        r = dict(trajectory=i, wall_x=float(wall[i]), door_y=float(door[i]), first_step=first, steps=last - first + 1)
        xy = xy_all[i][first : last + 1]
        r.update(score(xy, wall[i], door[i], args.margin, args.border))
        r["turn_angle"] = mean_turn_angle(xy)
        rows.append(r)
    log.info(
        "\n trajectory  steps    start (x, y)    end (x, y)      efficiency  deviation  border  turn angle of the dot"
    )
    for r in rows:
        log.info(
            " %10d  %2d to %2d  (%5.1f, %5.1f)  (%5.1f, %5.1f)  %10.2f  %9.1f  %6s  %8.1f deg",
            r["trajectory"],
            r["first_step"],
            r["first_step"] + r["steps"] - 1,
            r["start_x"],
            r["start_y"],
            r["end_x"],
            r["end_y"],
            r["efficiency"],
            r["deviation"],
            "touch" if r["touches_border"] else "clear",
            r["turn_angle"],
        )
    draw(rows, xy_all, args.data, args.out, "wall_selected")
    animate(rows, args.data, args.out, "wall_selected")
    log.info("figure and animation: %s/wall_selected.png, %s/wall_selected.gif", args.out, args.out)
    if args.export:
        export(rows, xy_all, args.data, os.path.join(args.out, "wall_frames.zip"))


EXPORT_README = """Frames of the selected stretches of the Wall (two-room) dataset of DINO-WM
(wall_single, re-hosted as facebook/jepa-wms wall/wall_single.zip).

One folder per stretch, named trajectory_<id>_steps_<first>-<last>:
  step_XXX.png   the stored frame, 224 x 224 RGB; XXX is the frame index in obses/episode_<id>.pth
  positions.csv  the agent's position in each frame, measured at the centre of the red dot,
                 in pixels of the 65 x 65 arena (x = column, y = row from the top);
                 the wall is centred at x = 32 (6 px wide), the door at y = 30 (8 px high)
"""


def export(rows: list[dict], xy_all, data: str, path: str) -> None:
    """The frames of every stretch as PNG files, with the dot positions, in one zip file."""
    from PIL import Image

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("wall_frames/README.txt", EXPORT_README)
        for r in rows:
            first, last = r["first_step"], r["first_step"] + r["steps"] - 1
            folder = f"wall_frames/trajectory_{r['trajectory']}_steps_{first:02d}-{last:02d}"
            v = frames_of(data, r["trajectory"])
            lines = ["step,x,y"]
            for t in range(first, last + 1):
                buf = io.BytesIO()
                Image.fromarray(v[t]).save(buf, format="PNG")
                zf.writestr(f"{folder}/step_{t:03d}.png", buf.getvalue())
                x, y = xy_all[r["trajectory"]][t]
                lines.append(f"{t},{x:.2f},{y:.2f}")
            zf.writestr(f"{folder}/positions.csv", "\n".join(lines) + "\n")
    log.info("frames of %d stretches in %s", len(rows), path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.join(os.environ.get("DATA_DIR", ""), "wall_single"))
    ap.add_argument("--out", default=os.path.join(os.environ.get("RESULTS_DIR", "."), "wall", "select"))
    ap.add_argument("--k", type=int, default=3, help="trajectories to keep")
    ap.add_argument("--positions", choices=["frames", "states"], default="frames", help="where positions come from")
    ap.add_argument("--window", type=int, default=0, help="fixed steps per stretch (0: the longest clean stretch)")
    ap.add_argument("--min-steps", type=int, default=15, help="shortest stretch to consider")
    ap.add_argument("--margin", type=float, default=10.0, help="minimum distance (px) of start and end from the wall")
    ap.add_argument("--border", type=float, default=2.0, help="minimum distance (px) from the outer border")
    ap.add_argument("--min-rightward", type=float, default=0.9, help="share of moving steps that go right")
    ap.add_argument("--max-backtrack", type=float, default=1.0, help="largest step back to the left (px)")
    ap.add_argument("--min-efficiency", type=float, default=0.85, help="shortest route through the door / path length")
    ap.add_argument("--max-stalled", type=float, default=0.1, help="share of steps without motion")
    ap.add_argument("--max-deviation", type=float, default=4.0, help="largest distance (px) from the shortest route")
    ap.add_argument("--direction", choices=["any", "up", "down"], default="any", help="up: ends higher in the image")
    ap.add_argument("--min-rise", type=float, default=5.0, help="px the agent must climb or fall for --direction")
    ap.add_argument("--workers", type=int, default=8, help="processes that read the frames")
    ap.add_argument("--check", type=int, nargs="*", default=None, help="stored positions vs frames (ids, or the kept)")
    ap.add_argument(
        "--show",
        nargs="+",
        default=None,
        metavar="ID:FIRST-LAST",
        help="draw these stretches (e.g. 1751:0-18) as wall_selected.png and .gif instead of ranking",
    )
    ap.add_argument("--export", action="store_true", help="with --show: also zip their frames as wall_frames.zip")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    os.makedirs(args.out, exist_ok=True)

    states = load(os.path.join(args.data, "states.pth")).double().numpy()
    n, t, dims = states.shape
    wall = per_trajectory(load(os.path.join(args.data, "wall_locations.pth")), n)
    door = per_trajectory(load(os.path.join(args.data, "door_locations.pth")), n)
    log.info("%d trajectories of %d steps; wall x %s, door y %s", n, t, np.unique(wall)[:5], np.unique(door)[:5])
    ix, iy = orientation(states, wall, door) if dims > 1 else (0, 1)
    stored = states[:, :, [ix, iy]]
    xy_all = frame_positions(args.data, n, args.out, args.workers) if args.positions == "frames" else stored
    lo, hi = np.nanmin(xy_all), np.nanmax(xy_all)
    if lo < -2 or hi > ARENA + 2:
        raise SystemExit(f"positions span {lo:.1f} to {hi:.1f}, not the 0..{ARENA - 1} arena; check the data layout")
    log.info("positions from the %s: %d per trajectory", args.positions, xy_all.shape[1])

    if args.show:
        show(args, xy_all, wall, door)
        return

    rows = []
    for i in range(n):
        r = dict(trajectory=i, wall_x=float(wall[i]), door_y=float(door[i]))
        r.update(best_stretch(xy_all[i], wall[i], door[i], args))
        rows.append(r)

    crossing = [r for r in rows if r["crosses"]]
    clean = sorted((r for r in rows if r["clean"]), key=lambda r: (-r["efficiency"], -r["x_travel"]))
    unit = f"stretch of {args.window} steps" if args.window else f"stretch of at least {args.min_steps} steps"
    if args.direction != "any":
        unit += f" (clean ones going {args.direction})"
    log.info(
        "%d of %d trajectories have a %s that goes from the left room to the right room in one crossing, "
        "%d of them cleanly",
        len(crossing),
        n,
        unit,
        len(clean),
    )
    ranked = clean + sorted(
        (r for r in crossing if not r["clean"]), key=lambda r: (-r["efficiency"], -r["rightward"], r["backtrack"])
    )
    for rank, r in enumerate(ranked, 1):
        r["rank"] = rank
    with open(os.path.join(args.out, "wall_candidates.csv"), "w", newline="") as fh:
        fields = ["rank", "trajectory", "first_step", "steps", "clean"]
        fields += [k for k in rows[0] if k not in fields]
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r.get("rank", n + 1 + r["trajectory"])))

    log.info(
        "\n rank  trajectory  steps    clean  start (x, y)    end (x, y)      "
        "rightward  backtrack  efficiency  deviation"
    )
    for r in ranked[:10]:
        log.info(
            "%5d  %10d  %2d to %2d  %5s  (%5.1f, %5.1f)  (%5.1f, %5.1f)  %9.2f  %9.2f  %10.2f  %9.1f",
            r["rank"],
            r["trajectory"],
            r["first_step"],
            r["first_step"] + r["steps"] - 1,
            "yes" if r["clean"] else "no",
            r["start_x"],
            r["start_y"],
            r["end_x"],
            r["end_y"],
            r["rightward"],
            r["backtrack"],
            r["efficiency"],
            r["deviation"],
        )
    best = ranked[: args.k]
    if not best:
        raise SystemExit("no trajectory crosses from the left room to the right room")
    if len(clean) < args.k:
        log.warning("only %d clean stretches; the rest of the top %d miss a threshold", len(clean), args.k)
    if len({(r["wall_x"], r["door_y"]) for r in best}) > 1:
        log.warning("the kept trajectories have different wall or door positions; the figure draws the first one's")
    draw(best, xy_all, args.data, args.out)
    log.info(
        "\nkeep: %s",
        ", ".join(f"{r['trajectory']} (steps {r['first_step']}-{r['first_step'] + r['steps'] - 1})" for r in best),
    )
    if args.check is not None:
        actions = load(os.path.join(args.data, "actions.pth")).double().numpy()
        for idx in args.check or [r["trajectory"] for r in best]:
            check_frames(args.data, idx, stored[idx], actions[idx])
    log.info("ranking and figure in %s", args.out)


if __name__ == "__main__":
    main()
