"""Figure style and the PCA comparison figure.

Colours: blue = encoder output of the real clip, orange = base denoiser output, aqua = action denoiser output,
grey = raw pixels, violet = DINOv2, dark grey = real motion.
"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from .metrics import mean_turn_angle
from .pca import path_pca
from .video import latent_frame_times

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
C_REAL, C_BASE, C_ACTION, C_PIXELS, C_DINO = "#2a78d6", "#eb6834", "#1baf7a", "#898781", "#6250d6"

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
    ("dino", "DINOv2"),
    ("enc", "Cosmos encoder output"),
    ("base", "Cosmos base denoiser output"),
    ("action", "Cosmos action denoiser output"),
]
DATASETS = {"bridge": "Bridge", "maze": "PointMaze"}
REAL_MOTION = {"bridge": "Real motion (gripper position)", "maze": "Real motion (ball position)"}
PANEL_COLORS = {"real": INK2, "dino": C_DINO, "enc": C_REAL, "base": C_BASE, "action": C_ACTION}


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
    """One row per video, one column per path: the real motion, DINOv2 and the three Cosmos stages.

    Each panel is one path on its own first two principal components, with raw axes at equal scale: the videos are
    independent, so nothing is shared, aligned or scaled between panels. `paths[sample.id][panel]` is a trajectory
    [T, D]. Returns the figure and one table row per video and panel.
    """
    apply_style()
    samples = [s for s in samples if s.dataset == dataset]
    columns = [("real", REAL_MOTION[dataset]), *PANELS]
    n_frames, stride = len(samples[0].frames), samples[0].stride
    every4 = latent_frame_times(1 + (n_frames - 1) // 4)
    fig = plt.figure(figsize=(3.1 * len(columns), 2.85 * len(samples) + 1.3), constrained_layout=True)
    subs = np.atleast_1d(fig.subfigures(len(samples) + 1, 1, height_ratios=[1] * len(samples) + [0.3]))
    rows = []
    for j, (s, sub) in enumerate(zip(samples, subs), 1):
        label = s.label if len(s.label) <= 120 else s.label[:119].rstrip() + "…"
        sub.suptitle(f"{j}   {label}", x=0.004, ha="left", fontsize=10, color=INK)
        for ax, (key, title) in zip(np.atleast_1d(sub.subplots(1, len(columns))), columns):
            if j == 1:
                ax.set_title(title, pad=8)
            z = s.pos if key == "real" else paths.get(s.id, {}).get(key)
            if z is None:
                blank_axes(ax)
                ax.text(0.5, 0.5, "not computed", ha="center", va="center", color=MUTED, transform=ax.transAxes)
                continue
            P, share = path_pca(z)
            a = mean_turn_angle(z)
            a4 = mean_turn_angle(z[every4]) if key in ("real", "dino") else np.nan
            color = PANEL_COLORS[key]
            ax.plot(P[:, 0], P[:, 1], color=color, lw=1.6, marker="o", ms=2.8 if len(P) > 20 else 4.2, zorder=3)
            ax.plot(*P[0], marker="o", ms=8.5, mfc=SURFACE, mec=INK2, mew=1.5, zorder=5)
            ax.plot(*P[-1], marker="s", ms=7, color=color, mec=SURFACE, mew=1.1, zorder=5)
            ax.set_aspect("equal", adjustable="datalim")
            ax.tick_params(labelsize=7)
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.yaxis.set_major_locator(MaxNLocator(4))
            angle = f"turn angle {a:.0f}°" + ("" if np.isnan(a4) else f", every 4th frame {a4:.0f}°")
            ax.set_xlabel(f"PC1 ({100 * share[0]:.0f}%)\n{angle}", fontsize=8.5)
            ax.set_ylabel(f"PC2 ({100 * share[1]:.0f}%)", fontsize=8.5)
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
                    "pc1_variance_pct": round(100 * float(share[0]), 1),
                    "pc2_variance_pct": round(100 * float(share[1]), 1),
                    "pca2_variance_kept_pct": round(100 * float(share.sum()), 1),
                }
            )

    unit = ("clip" if dataset == "bridge" else "episode") + ("" if len(samples) == 1 else "s")
    step = "" if stride == 1 else f", every {_ordinal(stride)} step"
    fig.suptitle(
        f"{DATASETS[dataset]}: {len(samples)} {unit}, {n_frames} frames each{step}",
        x=0.004,
        ha="left",
        fontsize=12,
        fontweight="bold",
    )
    subs[-1].text(
        0.004,
        0.5,
        "Each panel is one video on the first two principal components of its own path, with raw axes at equal "
        "scale; the path is not moved, turned or scaled. Circle = first frame, square = last frame.\n"
        "Axis labels: share of the path's variance on PC1 and PC2. Turn angle: mean angle between consecutive steps "
        "in the full space (0° straight, 90° unrelated, over 90° partly turning back).\n"
        "DINOv2: one CLS vector per frame. Cosmos: one latent frame per 4 video frames, so compare it with the "
        "every-4th-frame angles of the real motion and DINOv2.",
        color=MUTED,
        fontsize=8,
        va="center",
    )
    return fig, rows
