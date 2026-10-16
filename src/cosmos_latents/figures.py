"""Figure style and the two PCA comparison figures.

Colours: blue = encoder output of the real clip, orange = base denoiser output, aqua = action denoiser output,
grey = raw pixels. The three videos of a PCA figure use categorical slots 4-6 so they never read as stages.
"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np

from .metrics import decreasing_share, goal_distance, mean_turn_angle
from .pca import path_view, shared_view
from .video import latent_frame_times

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
C_REAL, C_BASE, C_ACTION, C_PIXELS = "#2a78d6", "#eb6834", "#1baf7a", "#898781"
VIDEO_COLORS = ["#eda100", "#e87ba4", "#008300"]

STYLE = {
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.family": "sans-serif",
    "font.size": 9.5,
    "text.color": INK,
    "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelcolor": INK2,
    "ytick.labelcolor": INK2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "legend.frameon": False,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
}

PANELS = [
    ("dino", "DINOv2 (paper's encoder)"),
    ("enc", "Cosmos encoder output"),
    ("base", "Cosmos base denoiser output"),
    ("action", "Cosmos action denoiser output"),
]
DATASETS = {"bridge": "Bridge", "maze": "PointMaze"}


def apply_style() -> None:
    plt.rcParams.update(STYLE)


def save_figure(fig, out_dir: str, name: str, formats: tuple[str, ...] = ("png", "pdf")) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for ext in formats:
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def blank_axes(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(GRID)


def draw_path(ax, xy: np.ndarray, color: str, label: str | None = None, ls="-", ms: float = 3.5) -> None:
    ax.plot(xy[:, 0], xy[:, 1], color=color, lw=1.8, ls=ls, marker="o", ms=ms, label=label, zorder=3)
    ax.plot(*xy[0], marker="o", ms=8, mfc=SURFACE, mec=color, mew=1.8, zorder=4)
    ax.plot(*xy[-1], marker="s", ms=6.5, color=color, mec=SURFACE, mew=1, zorder=4)


def _ordinal(n: int) -> str:
    return {2: "2nd", 3: "3rd"}.get(n, f"{n}th")


def pca_comparison(samples: list, paths: dict[str, dict[str, np.ndarray]], dataset: str):
    """Four panels (DINOv2 and the three Cosmos stages), one line per video.

    `paths[sample.id][panel]` is a trajectory [T, D]. Returns the figure and one table row per video and panel.
    """
    apply_style()
    samples = [s for s in samples if s.dataset == dataset]
    rows = []
    fig, axes = plt.subplots(1, 4, figsize=(13.6, 4.9))
    for ax, (key, title) in zip(axes, PANELS):
        ax.set_title(title, pad=8)
        blank_axes(ax)
        ax.axhline(0, color=AXIS, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.set_xlim(-1.18, 1.18)
        ax.set_ylim(-1.18, 1.18)
        ax.set_aspect("equal")
        angles, every4, kept, n_points = [], [], [], 0
        for j, (s, color) in enumerate(zip(samples, VIDEO_COLORS), 1):
            z = paths.get(s.id, {}).get(key)
            if z is None:
                continue
            P, k2 = path_view(z)
            a = mean_turn_angle(z)
            a4 = mean_turn_angle(z[latent_frame_times(1 + (len(z) - 1) // 4)]) if key == "dino" else np.nan
            angles.append(a)
            every4.append(a4)
            kept.append(k2)
            n_points = len(z)
            ax.plot(P[:, 0], P[:, 1], color=color, lw=2, marker="o", ms=3.2 if len(P) > 20 else 4.5, zorder=3)
            ax.plot(*P[0], marker="o", ms=9, mfc=SURFACE, mec=INK2, mew=1.6, zorder=5)
            ax.plot(*P[-1], marker="s", ms=7.5, color=color, mec=SURFACE, mew=1.2, zorder=5)
            ax.annotate(str(j), P[-1], xytext=(6, 5), textcoords="offset points", fontsize=8.5, color=INK2, zorder=6)
            rows.append(
                {
                    "dataset": DATASETS[dataset],
                    "video": s.id,
                    "label": s.label,
                    "panel": title,
                    "points": len(z),
                    "dims": z.shape[1],
                    "mean_turn_angle_deg": round(a, 1),
                    "mean_turn_angle_every_4th_frame_deg": "" if np.isnan(a4) else round(a4, 1),
                    "pca2_variance_kept_pct": round(100 * k2, 1),
                }
            )
        if not angles:
            ax.text(0, 0.35, "not computed", ha="center", color=MUTED)
            continue
        if key == "dino":
            text = (
                f"turn angle {np.nanmean(angles):.0f}° (every frame)\n"
                f"{np.nanmean(every4):.0f}° (every 4th frame)   2-D keeps {100 * np.mean(kept):.0f}%"
            )
        else:
            text = (
                f"turn angle {np.nanmean(angles):.0f}°\n{n_points} latent frames   2-D keeps {100 * np.mean(kept):.0f}%"
            )
        ax.set_xlabel(text, color=INK2, fontsize=9, labelpad=6)

    n_frames, stride = len(samples[0].frames), samples[0].stride
    unit = ("clip" if dataset == "bridge" else "episode") + ("" if len(samples) == 1 else "s")
    step = "" if stride == 1 else f", every {_ordinal(stride)} step"
    fig.suptitle(
        f"{DATASETS[dataset]}: {len(samples)} {unit}, {n_frames} frames each{step}",
        x=0.01,
        ha="left",
        fontsize=12,
        fontweight="bold",
    )
    handles = [plt.Line2D([], [], color=c, lw=2, marker="s", ms=6) for c in VIDEO_COLORS[: len(samples)]]
    labels = [
        f"{j}  {s.label if len(s.label) <= 46 else s.label[:45].rstrip() + '…'}" for j, s in enumerate(samples, 1)
    ]
    fig.legend(
        handles,
        labels,
        loc="lower left",
        ncol=len(samples),
        bbox_to_anchor=(0.01, 0.085),
        fontsize=9,
        handlelength=1.6,
        columnspacing=2.2,
    )
    fig.text(
        0.01,
        0.0,
        "Each line is one video: its own 2-D PCA, moved to start at the circle and turned so it ends on the dashed "
        "line (square); a straight path would lie on the dashed line.\nSizes are normalised. Turn angle: mean angle "
        "between consecutive steps in the full space (0° straight, 90° unrelated, over 90° partly turning back). "
        "2-D keeps: share of the\npath's variance the 2-D view shows. DINOv2: one vector per frame (CLS token, as in "
        "the paper). Cosmos: one latent frame per 4 video frames, so compare it with DINOv2's every-4th-frame angle.",
        color=MUTED,
        fontsize=7.8,
        va="bottom",
    )
    fig.tight_layout(rect=(0, 0.215, 1, 0.97))
    return fig, rows


REAL_MOTION = {"bridge": "Real motion (gripper position)", "maze": "Real motion (ball position)"}


def pca_shared(samples: list, paths: dict[str, dict[str, np.ndarray]], dataset: str):
    """Shared PCA and distance to the goal: the real motion as reference, then DINOv2 and the three Cosmos stages,
    one line per video.

    Top: the three videos of a column on their joint first two principal components, raw axes. Bottom: squared
    distance of each point to the last one (the goal), relative to the start, over the video frames. Each column also
    reports how often the real motion's distance falls at the same frames. Returns the figure and one table row per
    video and column.
    """
    apply_style()
    samples = [s for s in samples if s.dataset == dataset]
    n_frames = len(samples[0].frames)
    every4 = np.array(latent_frame_times(1 + (n_frames - 1) // 4))
    rows = []
    columns = [("real", REAL_MOTION[dataset]), *PANELS]
    fig, axes = plt.subplots(
        2, len(columns), figsize=(16.8, 6.6), gridspec_kw={"height_ratios": [1.15, 1], "hspace": 0.32}
    )
    for col, (key, title) in enumerate(columns):
        top, bottom = axes[0, col], axes[1, col]
        if key == "real":
            series = {s.id: s.pos for s in samples}
        else:
            series = {s.id: paths[s.id][key] for s in samples if key in paths.get(s.id, {})}
        used = [s for s in samples if s.id in series]
        top.set_title(title, pad=8)
        blank_axes(top)
        if not used:
            top.text(0.5, 0.5, "not computed", ha="center", color=MUTED, transform=top.transAxes)
            bottom.set_visible(False)
            continue
        views, kept = shared_view([series[s.id] for s in used])
        falls, real_falls = [], []
        for s, xy in zip(used, views):
            color = VIDEO_COLORS[samples.index(s)]
            z = series[s.id]
            t = np.arange(len(z)) if key in ("real", "dino") else every4[: len(z)]
            d = goal_distance(z)
            falls.append(decreasing_share(d))
            real_falls.append(decreasing_share(goal_distance(s.pos[t])))
            top.plot(xy[:, 0], xy[:, 1], color=color, lw=1.6, marker="o", ms=2.6 if len(xy) > 20 else 3.8, zorder=3)
            top.plot(*xy[0], marker="o", ms=8, mfc=SURFACE, mec=color, mew=1.6, zorder=5)
            top.plot(*xy[-1], marker="*", ms=12, color=color, mec=SURFACE, mew=0.8, zorder=5)
            bottom.plot(t, d, color=color, lw=1.6, marker="o", ms=2.4 if len(z) > 20 else 3.4, zorder=3)
            rows.append(
                {
                    "dataset": DATASETS[dataset],
                    "video": s.id,
                    "label": s.label,
                    "panel": title,
                    "steps": len(z) - 1,
                    "goal_distance_falls_pct_of_steps": round(100 * falls[-1], 1),
                    "real_motion_falls_pct_same_frames": round(100 * real_falls[-1], 1),
                    "shared_pca2_variance_kept_pct": round(100 * kept, 1),
                }
            )
        top.set_aspect("equal", adjustable="datalim")
        top.set_xlabel(f"PC1    (2-D keeps {100 * kept:.0f}%)", color=INK2, fontsize=8.5)
        top.set_ylabel("PC2", color=INK2, fontsize=8.5)
        tt = np.linspace(0, n_frames - 1, 50)
        bottom.plot(tt, (1 - tt / (n_frames - 1)) ** 2, color=AXIS, lw=1.2, ls=(0, (4, 3)), zorder=1)
        bottom.set_xlim(0, n_frames - 1)
        bottom.set_ylim(bottom=0)
        if key == "real":
            coarse = np.nanmean([decreasing_share(goal_distance(s.pos[every4])) for s in used])
            note = f"falls in {100 * np.nanmean(falls):.0f}%, every 4th frame {100 * coarse:.0f}%"
        else:
            note = f"falls in {100 * np.nanmean(falls):.0f}%, real motion {100 * np.nanmean(real_falls):.0f}%"
        bottom.set_xlabel(f"video frame\n({note})", color=INK2, fontsize=8.5)
        if col == 0:
            bottom.set_ylabel("distance² to the goal\n(relative to the start)", fontsize=8.5)

    unit = ("clip" if dataset == "bridge" else "episode") + ("" if len(samples) == 1 else "s")
    fig.suptitle(
        f"{DATASETS[dataset]}: shared PCA and distance to the goal, {len(samples)} {unit}",
        x=0.01,
        ha="left",
        fontsize=12,
        fontweight="bold",
    )
    handles = [plt.Line2D([], [], color=c, lw=2) for c in VIDEO_COLORS[: len(samples)]]
    labels = [f"{s.label if len(s.label) <= 46 else s.label[:45].rstrip() + '…'}" for s in samples]
    fig.legend(
        handles,
        labels,
        loc="lower left",
        ncol=len(samples),
        bbox_to_anchor=(0.01, 0.035),
        fontsize=9,
        handlelength=1.6,
        columnspacing=2.2,
    )
    fig.text(
        0.01,
        0.0,
        "Top: one PCA for the three videos of each column, raw axes; circle = start, star = goal (last frame). "
        "Bottom: squared distance of each point to the goal, divided by its value at the start; dashed = a straight "
        "path at\nconstant speed. Below each panel: share of steps in which the distance falls, and the same share "
        "for the real motion at the same frames. Cosmos has one point per 4 video frames.",
        color=MUTED,
        fontsize=7.8,
        va="bottom",
    )
    fig.subplots_adjust(left=0.06, right=0.99, top=0.9, bottom=0.23, wspace=0.3)
    return fig, rows
