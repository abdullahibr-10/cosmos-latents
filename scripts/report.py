"""Tables and figures for Exp 1-3, the turn angles on 100 Bridge clips (CPU).

python scripts/report.py $RESULTS_DIR                 # -> $RESULTS_DIR/bridge/turn_angles/
python scripts/report.py $RESULTS_DIR --no-pixels     # skip the raw-pixel reference (no video decoding)

exp1/        encoder output of the real clip; raw-pixel reference; example paths
exp2/, exp3/ denoiser output vs the real clip; curvature along the denoising steps; example paths
comparison/  all latents side by side
tables.md    every table
README.md    what each figure shows, with the main numbers
"""

import argparse
import csv
import glob
import json
import logging
import os

import matplotlib.pyplot as plt
import numpy as np

from cosmos_latents.data import bridge_video_path, find_annotation
from cosmos_latents.figures import (
    AXIS,
    C_ACTION,
    C_BASE,
    C_PIXELS,
    C_REAL,
    INK,
    INK2,
    MUTED,
    SURFACE,
    apply_style,
    blank_axes,
    draw_path,
    save_figure,
)
from cosmos_latents.metrics import latent_states, spearman_distance, turn_angles
from cosmos_latents.pca import project_2d
from cosmos_latents.video import group_means, latent_frame_times, pixel_trajectory, read_video

log = logging.getLogger("report")

EXPERIMENTS = {
    "exp2": dict(model="base denoiser", given="first frame + instruction text", color=C_BASE, short="base denoiser"),
    "exp3": dict(
        model="action-conditioned denoiser",
        given="first frame + robot actions",
        color=C_ACTION,
        short="action denoiser",
    ),
}
STATS_HEADER = [
    "latent",
    "shape (C x T x H x W)",
    "clips",
    "angles",
    "mean angle (deg)",
    "median (deg)",
    "mean cos",
    "rho mean",
]


def clip_mean(a: np.ndarray) -> float:
    return float(a.mean()) if len(a) else np.nan


def ci95(values) -> tuple[float, float]:
    v = np.asarray([u for u in values if np.isfinite(u)])
    return (float(v.mean()), float(1.96 * v.std(ddof=1) / np.sqrt(len(v)))) if len(v) > 1 else (np.nan, np.nan)


def shape_str(shapes) -> str:
    s = np.array(shapes)
    t = f"{s[:, 1].min()}" if s[:, 1].min() == s[:, 1].max() else f"{s[:, 1].min()}-{s[:, 1].max()}"
    return f"{s[0, 0]} x {t} x {s[0, 2]} x {s[0, 3]}"


def stats_row(label, angles_per_clip, rhos, shape=""):
    a = np.concatenate(angles_per_clip) if angles_per_clip else np.zeros(0)
    if not len(a):
        return [label, shape, len(angles_per_clip), 0, np.nan, np.nan, np.nan, np.nan]
    return [
        label,
        shape,
        len(angles_per_clip),
        len(a),
        float(a.mean()),
        float(np.median(a)),
        float(np.cos(np.radians(a)).mean()),
        float(np.nanmean(rhos)) if len(rhos) else np.nan,
    ]


def write_csv(path, header, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def md_table(header, rows) -> str:
    def fmt(h, v):
        if not isinstance(v, float):
            return str(v)
        if not np.isfinite(v):
            return "n/a"
        h = h.lower()
        if "wilcoxon" in h:
            return f"{v:.2g}"
        if "difference" in h:
            return f"{v:+.1f}"
        if "cos" in h:
            return f"{v:+.3f}"
        if "rho" in h or h == "sigma":
            return f"{v:.3f}"
        return f"{v:.1f}"

    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(fmt(h, v) for h, v in zip(header, r)) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def load_exp1(d):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "*.npz"))):
        x = dict(np.load(f))
        n_latent = len(x["z_clip"])
        x["angles"] = turn_angles(x["z_clip"])
        x["state_l"] = latent_states(x["state"][:, :3], n_latent)
        x["rho"] = spearman_distance(x["z_clip"], x["state_l"])
        x["idx"] = latent_frame_times(n_latent)
        out[os.path.splitext(os.path.basename(f))[0]] = x
    return out


def load_generated(d, keep=()):
    """Per-clip summaries, one file at a time (Exp 2 files are ~130 MB); full paths only for `keep`.
    Real and generated latents are compared on the frames both have, from the last conditioning frame on."""
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "*.npz"))):
        name = os.path.splitext(os.path.basename(f))[0]
        with np.load(f) as x:
            nc = int(x["n_cond"])
            zr, zg = x["z_real"], x["z_gen"]
            L = min(len(zr), len(zg))
            st = latent_states(x["state"][:, :3], L)[nc - 1 :]
            real, gen = zr[nc - 1 : L], zg[nc - 1 : L]
            ls = tuple(int(v) for v in x["latent_shape"])
            q = dict(
                real_ang=turn_angles(real),
                gen_ang=turn_angles(gen),
                rho_real=spearman_distance(real, st),
                rho_gen=spearman_distance(gen, st),
                path_real=clip_mean(turn_angles(zr[nc:L])),
                path_final=clip_mean(turn_angles(zg[nc:L])),
                shape=(ls[0], L - nc + 1, ls[2], ls[3]),
                shape_real=(ls[0], L - nc + 1, ls[2], ls[3]),
                x0=None,
                sigmas=None,
                state_xy=x["state"][:, :2],
                guidance=float(x["guidance"]),
            )
            if x["x0_steps"].ndim == 3:
                x0 = x["x0_steps"]
                q["x0"] = np.array([clip_mean(turn_angles(x0[k][nc:L].astype(np.float32))) for k in range(len(x0))])
                q["sigmas"] = np.asarray(x["sigmas"], float)
            if name in keep:
                q["real"], q["gen"] = real.astype(np.float32), gen.astype(np.float32)
        out[name] = q
    guidances = sorted({q["guidance"] for q in out.values()})
    if len(guidances) > 1:
        raise SystemExit(f"{d} mixes runs with guidance {guidances}; rerun the experiment to finish it")
    return out


def pixel_reference(e1, data_dir, res=(256, 320)):
    """Raw pixels of the Exp 1 clips, framed as for the model: every frame, at the latent frames' times and as
    4-frame means."""
    out = {}
    for name, x in e1.items():
        ann = find_annotation(data_dir, name)
        if ann is None:
            continue
        with open(ann) as fh:
            meta = json.load(fh)
        T, n_latent = int(x["n_frames"]), len(x["z_clip"])
        frames = read_video(bridge_video_path(os.path.join(data_dir, "bridge"), meta))[:T]
        if len(frames) < T:
            continue
        P = pixel_trajectory(frames, res)
        idx = x["idx"]
        out[name] = dict(
            angles=turn_angles(P[idx]),
            rho=spearman_distance(P[idx], x["state_l"]),
            every=turn_angles(P),
            means=turn_angles(group_means(P, n_latent)),
        )
    return out


def fig_rows(rows, out, name, title):
    """Turn-angle distribution (left) and per-clip rho (right), one row per latent."""
    rows = [r for r in rows if len(r["angles"])]
    if not rows:
        return
    n = len(rows)
    fig, (a1, a2) = plt.subplots(
        1, 2, figsize=(10, 0.62 * n + 1.9), sharey=True, gridspec_kw={"width_ratios": [1.6, 1], "wspace": 0.14}
    )
    ys = np.arange(n)[::-1]
    for y, r in zip(ys, rows):
        for ax, vals in ((a1, r["angles"]), (a2, r["rhos"])):
            v = np.asarray([u for u in vals if np.isfinite(u)])
            if not len(v):
                continue
            q5, q25, q50, q75, q95 = np.percentile(v, [5, 25, 50, 75, 95])
            ax.plot([q5, q95], [y, y], color=r["color"], lw=1.2, solid_capstyle="round")
            ax.add_patch(
                plt.Rectangle(
                    (q25, y - 0.18), q75 - q25, 0.36, facecolor=r["color"], alpha=0.28, edgecolor=r["color"], lw=1.2
                )
            )
            ax.plot([q50, q50], [y - 0.18, y + 0.18], color=r["color"], lw=2)
            ax.plot(v.mean(), y, "o", ms=6, color=r["color"], mec=SURFACE, mew=1.5, zorder=3)
        a1.text(
            0.995,
            y + 0.24,
            f"mean {np.mean(r['angles']):.1f}°",
            transform=a1.get_yaxis_transform(),
            ha="right",
            va="bottom",
            color=INK,
            fontsize=8.5,
        )
    qs = np.array([np.percentile(r["angles"], [5, 95]) for r in rows])
    a1.set_xlim(max(0, min(80, qs[:, 0].min() - 5)), min(180, max(120, qs[:, 1].max() + 12)))
    a1.axvline(90, color=MUTED, lw=1, ls=(0, (2, 2)), zorder=1)
    a1.text(90, n - 0.35, " 90° unrelated steps", color=INK2, fontsize=8, va="bottom")
    a1.set_yticks(ys)
    a1.set_yticklabels([r["label"] for r in rows])
    a1.set_ylim(-0.7, n - 0.1)
    a1.set_xlabel(
        "turn angle between consecutive latent frames (°)\n0 straight · 90 unrelated · >90 partly turning back"
    )
    a1.set_title("Curvature")
    a2.set_xlabel("Spearman ρ per clip\nlatent distance vs end-effector distance")
    a2.set_xlim(-0.25, 1.0)
    a2.set_title("Agreement with the arm motion")
    for ax in (a1, a2):
        ax.grid(axis="y", visible=False)
    a1.tick_params(axis="y", length=0)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11.5, fontweight="bold", y=1.02)
    fig.text(
        0.01,
        -0.14,
        "Box: middle 50% of all turn angles, thick line: median, whiskers: 5-95%, dot: mean.",
        color=MUTED,
        fontsize=7.8,
    )
    save_figure(fig, out, name)


def fig_paired(real, gen, color, out, name, title, who):
    from scipy.stats import wilcoxon

    ok = np.isfinite(real) & np.isfinite(gen)
    if not ok.any():
        return np.nan
    r, g = real[ok], gen[ok]
    p = wilcoxon(g, r).pvalue if ok.sum() >= 6 and np.any(g != r) else np.nan
    allv = np.r_[r, g]
    lo, hi = np.floor(allv.min() / 5) * 5 - 2, np.ceil(allv.max() / 5) * 5 + 2
    fig, ax = plt.subplots(figsize=(4.6, 4.5))
    ax.plot([lo, hi], [lo, hi], color=AXIS, lw=1, zorder=1)
    ax.scatter(r, g, s=26, color=color, edgecolor=SURFACE, linewidth=0.8, zorder=3)
    stats = f"{len(r)} clips, {(g < r).mean():.0%} below the diagonal\nmean difference {np.mean(g - r):+.1f}°"
    if np.isfinite(p):
        stats += f", Wilcoxon p = {p:.2g}"
    ax.text(
        0.04,
        0.96,
        stats,
        transform=ax.transAxes,
        va="top",
        fontsize=8.5,
        color=INK,
        bbox=dict(boxstyle="square,pad=0.25", fc=SURFACE, ec="none"),
        zorder=5,
    )
    ax.text(hi - 1, lo + 1, f"{who} output straighter", ha="right", va="bottom", color=INK2, fontsize=8)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("encoder output of the real clip: mean turn angle (°)")
    ax.set_ylabel(f"{who} output: mean turn angle (°)")
    ax.set_title(title)
    save_figure(fig, out, name)
    return float(p)


def fig_denoising(p, out, name, title):
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    s, m, e = p["sigma"], p["mean"], p["ci"]
    ax.fill_between(s, m - e, m + e, color=p["color"], alpha=0.18, lw=0)
    ax.plot(s, m, color=p["color"], lw=2, marker="o", ms=4 if len(s) < 15 else 0)
    ax.axhline(p["real"], color=C_REAL, lw=1.2, ls=(0, (4, 2)))
    ax.text(s.max(), p["real"] - 0.3, " encoder output of the real clip", color=INK2, fontsize=8, va="top", ha="left")
    ax.plot(0, p["final"], marker="D", ms=6, color=p["color"], mec=SURFACE, mew=1.2, clip_on=False, zorder=4)
    ax.text(0, p["final"], "  final\n  output", color=INK2, fontsize=8, va="center", ha="left")
    ax.axhline(90, color=MUTED, lw=1, ls=(0, (2, 2)))
    ax.set_xlim(1.02, -0.02)
    ax.set_xlabel("noise level σ   (1 = pure noise  →  0 = finished)")
    ax.set_ylabel("turn angle of the estimated clean latent (°)")
    ax.set_title(title)
    fig.text(
        0.01,
        -0.12,
        "x0 = x_t - σ·v at each sampling step. Line: mean over clips, band: 95% CI; generated frames only.",
        color=MUTED,
        fontsize=7.8,
    )
    save_figure(fig, out, name)


def corner(ax, text):
    ax.text(
        0.03,
        0.03,
        text,
        transform=ax.transAxes,
        color=INK,
        fontsize=8.5,
        zorder=6,
        bbox=dict(boxstyle="square,pad=0.2", fc=SURFACE, ec="none", alpha=0.9),
    )


def fig_examples(rows, out, name, title, column_title):
    """One row per clip: gripper path from the dataset, latent path(s) in 2-D."""
    if not rows:
        return
    fig, axes = plt.subplots(len(rows), 2, figsize=(6.6, 2.9 * len(rows)), squeeze=False)
    for r, (clip, xy, panel) in enumerate(rows):
        a, b = axes[r]
        blank_axes(a)
        blank_axes(b)
        draw_path(a, xy, INK2)
        a.set_ylabel(f"clip {clip}", color=INK2)
        panel(b, r == 0)
        if r == 0:
            a.set_title("gripper path (x, y)", fontsize=9.5)
            b.set_title(column_title, fontsize=9.5)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.text(
        0.01,
        0.0,
        "Latent panel: 2-D PCA of the path, for display only; circle = start, square = end;\n"
        "number = mean turn angle in the full latent space.",
        color=MUTED,
        fontsize=7.8,
    )
    save_figure(fig, out, name)


def fig_dots(rows, out, name, title):
    rows = [r for r in rows if np.isfinite(r[1])]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(7.4, 0.45 * len(rows) + 1.3))
    ys = np.arange(len(rows))[::-1]
    for y, (_, m, e, color) in zip(ys, rows):
        ax.errorbar(m, y, xerr=e, fmt="o", ms=7, color=color, mec=SURFACE, mew=1.5, elinewidth=1.4, capsize=0)
        ax.text(m + e + 0.6, y, f"{m:.1f}°", va="center", color=INK, fontsize=9)
    ax.axvline(90, color=MUTED, lw=1, ls=(0, (2, 2)))
    ax.set_xlim(min(88, min(r[1] - r[2] for r in rows) - 2), max(r[1] + r[2] for r in rows) + 5)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("mean turn angle (°), 95% CI over clips")
    ax.set_title(title)
    save_figure(fig, out, name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results")
    ap.add_argument("--data", default=os.environ.get("DATA_DIR", ""))
    ap.add_argument("--no-pixels", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    apply_style()
    out = args.out or os.path.join(args.results, "bridge", "turn_angles")
    dirs = {k: os.path.join(out, k) for k in ("exp1", "exp2", "exp3", "comparison")}
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)

    e1 = load_exp1(os.path.join(args.results, "exp1"))

    def ids(exp):
        return {os.path.splitext(os.path.basename(f))[0] for f in glob.glob(os.path.join(args.results, exp, "*.npz"))}

    def longest3(names):
        return sorted(names, key=lambda n: (-len(e1[n]["z_clip"]), n))[:3]

    n2, n3 = ids("exp2"), ids("exp3")
    examples = longest3([n for n in e1 if n in n3 and (not n2 or n in n2)] or list(e1))
    examples2 = [n for n in examples if n in n2] or longest3([n for n in e1 if n in n2])
    gen = {
        "exp2": load_generated(os.path.join(args.results, "exp2"), keep=examples2),
        "exp3": load_generated(os.path.join(args.results, "exp3"), keep=examples),
    }
    pix = pixel_reference(e1, args.data) if (e1 and not args.no_pixels and args.data) else {}
    log.info(
        "clips: exp1 %d, exp2 %d, exp3 %d, pixel reference %d", len(e1), len(gen["exp2"]), len(gen["exp3"]), len(pix)
    )

    notes = {}
    md = [
        "# Latents of Cosmos-Predict2.5-2B on Bridge\n",
        "Turn angle: angle between consecutive steps of the latent path (0 straight, 90 unrelated, >90 partly "
        "turning back). rho: Spearman correlation of latent distance with end-effector distance.\n",
    ]

    # Exp 1
    if e1:
        names = list(e1)
        enc = [e1[n]["angles"] for n in names]
        t1 = [
            stats_row(
                "encoder output, real clip",
                enc,
                [e1[n]["rho"] for n in names],
                shape_str([e1[n]["latent_shape"] for n in names]),
            )
        ]
        rows = [
            dict(
                label="encoder output (real clip)",
                color=C_REAL,
                angles=np.concatenate(enc),
                rhos=[e1[n]["rho"] for n in names],
            )
        ]
        pn = [n for n in names if n in pix]
        if pn:
            t1.append(
                stats_row(
                    "raw pixels at the same times",
                    [pix[n]["angles"] for n in pn],
                    [pix[n]["rho"] for n in pn],
                    "3 x T x 256 x 320",
                )
            )
            rows.append(
                dict(
                    label="raw pixels, same times",
                    color=C_PIXELS,
                    angles=np.concatenate([pix[n]["angles"] for n in pn]),
                    rhos=[pix[n]["rho"] for n in pn],
                )
            )
        notes["exp1"] = dict(shape=t1[0][1], clips=t1[0][2], mean=t1[0][4])
        write_csv(os.path.join(dirs["exp1"], "exp1_table1_summary.csv"), STATS_HEADER, t1)
        md += ["## Exp 1: VAE encoder output\n", "### Table 1.1 Summary\n", md_table(STATS_HEADER, t1)]
        fig_rows(rows, dirs["exp1"], "exp1_fig1_curvature", "Exp 1 · VAE encoder output of the real Bridge clip")

        if pn:
            reps = [
                ("pixels, every frame", [pix[n]["every"] for n in pn], C_PIXELS),
                ("pixels at the latent frames' times", [pix[n]["angles"] for n in pn], C_PIXELS),
                ("pixels, mean of each 4-frame group", [pix[n]["means"] for n in pn], C_PIXELS),
                (
                    "encoder, each frame alone, same times",
                    [turn_angles(e1[n]["z_frame"][e1[n]["idx"]]) for n in pn],
                    C_REAL,
                ),
                ("encoder output (what the DiT uses)", [e1[n]["angles"] for n in pn], C_REAL),
                ("encoder output without latent frame 0", [turn_angles(e1[n]["z_clip"][1:]) for n in pn], C_REAL),
            ]
            t12 = [[label, len(pn), *ci95([clip_mean(v) for v in angles])] for label, angles, _color in reps]
            header = ["representation", "clips", "mean of clip means (deg)", "95% CI"]
            write_csv(os.path.join(dirs["exp1"], "exp1_table2_pixel_reference.csv"), header, t12)
            md += ["### Table 1.2 Encoder output vs raw pixels, same clips and times\n", md_table(header, t12)]
            fig_dots(
                [(r[0], r[2], r[3], c) for r, (_, _, c) in zip(t12, reps)],
                dirs["exp1"],
                "exp1_fig2_pixel_reference",
                "Exp 1 · encoder output vs raw pixels",
            )

        def panel_exp1(n):
            def panel(ax, first):
                draw_path(ax, project_2d([e1[n]["z_clip"]])[0], C_REAL)
                corner(ax, f"{np.mean(e1[n]['angles']):.0f}°")

            return panel

        fig_examples(
            [(n, e1[n]["state"][:, :2], panel_exp1(n)) for n in examples],
            dirs["exp1"],
            "exp1_fig3_examples",
            "Exp 1 · encoder output, example clips",
            "encoder output (2-D view)",
        )

    # Exp 2 and Exp 3
    for k, meta in EXPERIMENTS.items():
        e, num = gen[k], k[-1]
        if not e:
            continue
        names = list(e)
        real_a = [e[n]["real_ang"] for n in names]
        gen_a = [e[n]["gen_ang"] for n in names]
        t1 = [
            stats_row(
                f"{meta['short']} output",
                gen_a,
                [e[n]["rho_gen"] for n in names],
                shape_str([e[n]["shape"] for n in names]),
            ),
            stats_row(
                "encoder output of the real clip, same frames",
                real_a,
                [e[n]["rho_real"] for n in names],
                shape_str([e[n]["shape_real"] for n in names]),
            ),
        ]
        write_csv(os.path.join(dirs[k], f"{k}_table1_summary.csv"), STATS_HEADER, t1)
        fig_rows(
            [
                dict(
                    label=f"{meta['short']} output",
                    color=meta["color"],
                    angles=np.concatenate(gen_a),
                    rhos=[e[n]["rho_gen"] for n in names],
                ),
                dict(
                    label="encoder output of the real clip",
                    color=C_REAL,
                    angles=np.concatenate(real_a),
                    rhos=[e[n]["rho_real"] for n in names],
                ),
            ],
            dirs[k],
            f"{k}_fig1_curvature",
            f"Exp {num} · {meta['model']} output ({meta['given']})",
        )

        r = np.array([clip_mean(v) for v in real_a])
        g = np.array([clip_mean(v) for v in gen_a])
        p = fig_paired(
            r,
            g,
            meta["color"],
            dirs[k],
            f"{k}_fig2_vs_real_clip",
            f"Exp {num} · {meta['short']} vs real clip, per clip",
            meta["short"],
        )
        ok = np.isfinite(r) & np.isfinite(g)
        t2h = [
            "clips",
            "real clip (deg)",
            f"{meta['short']} output (deg)",
            "mean difference (deg)",
            "clips where the output is straighter",
            "Wilcoxon p",
        ]
        t2 = [
            [
                int(ok.sum()),
                float(r[ok].mean()),
                float(g[ok].mean()),
                float((g - r)[ok].mean()),
                f"{(g[ok] < r[ok]).mean():.0%}",
                p,
            ]
        ]
        write_csv(os.path.join(dirs[k], f"{k}_table2_vs_real_clip.csv"), t2h, t2)
        notes[k] = dict(
            shape=t1[0][1],
            clips=int(ok.sum()),
            guidance=e[names[0]]["guidance"],
            gen=t1[0][4],
            real=t1[1][4],
            r=t2[0][1],
            g=t2[0][2],
            diff=t2[0][3],
            share=t2[0][4],
            p=p,
        )
        md += [
            f"## Exp {num}: {meta['model']} output ({meta['given']}, guidance {e[names[0]]['guidance']:g})\n",
            f"### Table {num}.1 Summary\n",
            md_table(STATS_HEADER, t1),
            f"### Table {num}.2 Output vs real clip, per-clip means\n",
            md_table(t2h, t2),
        ]

        qs = [q for q in e.values() if q["x0"] is not None]
        if qs:
            K = min(len(q["x0"]) for q in qs)
            per = np.array([q["x0"][:K] for q in qs])
            sig = qs[0]["sigmas"][:K]
            mean = np.nanmean(per, 0)
            ci = np.array([ci95(per[:, j])[1] for j in range(K)])
            path = dict(
                sigma=sig,
                mean=mean,
                ci=np.nan_to_num(ci),
                color=meta["color"],
                real=np.nanmean([q["path_real"] for q in qs]),
                final=np.nanmean([q["path_final"] for q in qs]),
            )
            fig_denoising(
                path, dirs[k], f"{k}_fig3_denoising_steps", f"Exp {num} · curvature along the denoising steps"
            )
            t3h = ["recorded estimate", "sigma", "mean angle (deg)", "95% CI"]
            t3 = [[j, float(sig[j]), float(mean[j]), float(ci[j])] for j in range(K)] + [
                ["final", 0.0, path["final"], np.nan]
            ]
            write_csv(os.path.join(dirs[k], f"{k}_table3_denoising_steps.csv"), t3h, t3)
            md += [
                f"### Table {num}.3 Curvature of the clean-latent estimate along the denoising steps\n",
                "One row per recorded estimate, from pure noise to the output, on the generated latent frames only "
                "(without the conditioning frame), so the final row differs slightly from Table "
                f"{num}.1.\n",
                md_table(t3h, t3),
            ]

        keep = [n for n in (examples2 if k == "exp2" else examples) if n in e and "real" in e[n]]

        def panel_gen(n, e=e, meta=meta):
            def panel(ax, first):
                pr, pg = project_2d([e[n]["real"], e[n]["gen"]])
                draw_path(ax, pr, C_REAL, "real clip (encoder)")
                draw_path(ax, pg, meta["color"], f"{meta['short']} output", ls=(0, (3, 1.5)))
                corner(ax, f"real {np.mean(e[n]['real_ang']):.0f}°   output {np.mean(e[n]['gen_ang']):.0f}°")
                if first:
                    ax.legend(loc="upper right", fontsize=7.5, handlelength=1.6)

            return panel

        fig_examples(
            [(n, e[n]["state_xy"], panel_gen(n)) for n in keep],
            dirs[k],
            f"{k}_fig4_examples",
            f"Exp {num} · {meta['short']} output vs real clip, example clips",
            "latent paths (2-D view)",
        )

    # all latents side by side
    crow, cfig = [], []
    if pix:
        pa = [pix[n]["angles"] for n in pix]
        crow.append(stats_row("raw pixels of the real clip", pa, [pix[n]["rho"] for n in pix], "3 x T x 256 x 320"))
        cfig.append(
            dict(label="raw pixels", color=C_PIXELS, angles=np.concatenate(pa), rhos=[pix[n]["rho"] for n in pix])
        )
    if e1:
        crow.append(
            stats_row(
                "Exp 1: encoder output",
                [e1[n]["angles"] for n in e1],
                [e1[n]["rho"] for n in e1],
                shape_str([e1[n]["latent_shape"] for n in e1]),
            )
        )
        cfig.append(
            dict(
                label="Exp 1: encoder output",
                color=C_REAL,
                angles=np.concatenate([e1[n]["angles"] for n in e1]),
                rhos=[e1[n]["rho"] for n in e1],
            )
        )
    for k, meta in EXPERIMENTS.items():
        e = gen[k]
        if e:
            label = f"Exp {k[-1]}: {meta['short']} output"
            crow.append(
                stats_row(
                    label,
                    [q["gen_ang"] for q in e.values()],
                    [q["rho_gen"] for q in e.values()],
                    shape_str([q["shape"] for q in e.values()]),
                )
            )
            cfig.append(
                dict(
                    label=label,
                    color=meta["color"],
                    angles=np.concatenate([q["gen_ang"] for q in e.values()]),
                    rhos=[q["rho_gen"] for q in e.values()],
                )
            )
    if crow:
        write_csv(os.path.join(dirs["comparison"], "comparison_table.csv"), STATS_HEADER, crow)
        fig_rows(cfig, dirs["comparison"], "comparison_fig1_all_latents", "All latents")
        md += ["## All latents\n", md_table(STATS_HEADER, crow)]
    with open(os.path.join(out, "tables.md"), "w") as fh:
        fh.write("\n".join(md))
    with open(os.path.join(out, "README.md"), "w") as fh:
        fh.write(readme(notes))
    log.info("report in %s", out)


def readme(notes: dict) -> str:
    """results/bridge/turn_angles/README.md: what each file shows, with the numbers of this run."""
    lines = [
        "# Report: what each file shows\n",
        "Three latents were taken out of Cosmos-Predict2.5-2B for the same Bridge clips. Each is a sequence of latent "
        "frames over time; every figure asks how straight that sequence moves (turn angle between consecutive steps: "
        "0 straight, 90 unrelated, >90 partly turning back). All numbers are in `tables.md`. This file is written by "
        "`scripts/report.py`.\n",
        "Colours: blue = encoder output of the real clip, orange = base denoiser output, aqua = action denoiser "
        "output, grey = raw pixels (reference only).\n",
    ]
    if "exp1" in notes:
        n = notes["exp1"]
        lines += [
            "## exp1/  VAE encoder output of the real clip\n",
            f"Latent shape {n['shape']}, {n['clips']} clips, mean turn angle {n['mean']:.1f} deg.\n",
            "- `exp1_fig1_curvature`: distribution of turn angles of the encoder output (left) and how well latent "
            "distances follow the arm (right); raw pixels of the same frames as a reference row.",
            "- `exp1_fig2_pixel_reference`: mean turn angle of the encoder output next to the raw video measured the "
            "same way, to judge whether the encoder adds or removes curvature.",
            "- `exp1_fig3_examples`: three clips: the gripper path from the dataset and the encoder output's path "
            "(2-D view).\n",
        ]
    titles = {
        "exp2": "base 2B denoiser output, given first frame + instruction text",
        "exp3": "action-conditioned denoiser output, given first frame + real robot actions",
    }
    for k, title in titles.items():
        if k not in notes:
            continue
        n = notes[k]
        lines += [
            f"## {k}/  {title}\n",
            f"Latent shape {n['shape']} (the latent frames the real clip also has), {n['clips']} clips, guidance "
            f"{n['guidance']:g}. Mean turn angle over all angles: output {n['gen']:.1f} deg, encoder output of the "
            f"real clip on the same frames {n['real']:.1f} deg. Mean of clip means: {n['r']:.1f} -> {n['g']:.1f} deg "
            f"({n['diff']:+.1f} deg), output straighter in {n['share']} of clips, Wilcoxon p = {n['p']:.2g}.\n",
            f"- `{k}_fig1_curvature`: turn angles and arm-tracking of the denoiser output next to the encoder output "
            "of the real clip over the same frames.",
            f"- `{k}_fig2_vs_real_clip`: one dot per clip, real (x) vs denoiser output (y); below the diagonal = the "
            "output is straighter for that clip.",
            f"- `{k}_fig3_denoising_steps`: during sampling the model keeps estimating the finished latent; this is "
            "the turn angle of the recorded estimates from pure noise (left) to finished (right), on the generated "
            "latent frames only.",
            f"- `{k}_fig4_examples`: three clips: gripper path, and the real vs generated latent paths (2-D view).\n",
        ]
    lines += [
        "## comparison/\n",
        "- `comparison_fig1_all_latents`: the three latents (encoder output, base denoiser output, action denoiser "
        "output) and raw pixels in one figure.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
