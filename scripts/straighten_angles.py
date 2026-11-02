"""Turn angles of generated latents per checkpoint: one row per folder of scripts/exp_denoiser.py outputs (CPU).

For every folder (the released model, or a checkpoint of ours run with --checkpoint) and the clips it holds:
    frame       mean turn angle in degrees of the generated latent, one point per latent frame (Exp 3's number),
                and of the real clip's encoder output on the same frames; clips straighter than real: share of clips
                whose generated path turns less than the real one, and the mean per-clip difference
    token       the same per 2 x 2 latent patch (the DiT's token grid, what the curvature loss of
                cosmos_latents.straighten trains), and the curvature loss itself (mean 1 - cos) of both latents
    x0_hat      angle of the denoiser's one-step estimate along the sampling chain, at the recorded step nearest to
                sigma 0.9 and 0.5 and at the last step
Frames before the last conditioning frame are left out, as in scripts/report.py. Writes a Markdown table.

    python scripts/straighten_angles.py released=$RESULTS_DIR/exp3 20k=$RESULTS_DIR/bridge/angles/straightA_020000 \
        --out $RESULTS_DIR/bridge/angles/table.md
"""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import torch

from cosmos_latents.curvature import curvature_loss, curvature_stats, latent_tokens
from cosmos_latents.metrics import turn_angles

SIGMAS = (0.9, 0.5)
COLUMNS = [
    "run",
    "clips",
    "frame real (deg)",
    "frame generated (deg)",
    "clips straighter than real",
    "mean difference (deg)",
    "token real (deg)",
    "token generated (deg)",
    "curvature loss real",
    "curvature loss generated",
    *[f"x0_hat frame at sigma {s} (deg)" for s in SIGMAS],
    "x0_hat frame at the last step (deg)",
]


def token_curvature(z: np.ndarray, shape: tuple[int, ...]) -> tuple[float, float]:
    """(mean 1 - cos, mean angle in degrees) over the 2 x 2 patch paths of a latent z [T, C*h*w] with latent shape
    (C, T, h, w)."""
    c, _, h, w = shape
    x = torch.from_numpy(np.ascontiguousarray(z, dtype=np.float32)).view(len(z), c, h, w).permute(1, 0, 2, 3)[None]
    loss, cos, weight = curvature_loss(latent_tokens(x, "patch", 2))
    return float(loss), curvature_stats(cos, weight).mean_angle


def clip_mean(angles: np.ndarray) -> float:
    return float(angles.mean()) if len(angles) else float("nan")


def summarize(folder: str) -> dict[str, float | int]:
    files = sorted(glob.glob(os.path.join(folder, "*.npz")))
    if not files:
        raise FileNotFoundError(f"no outputs of exp_denoiser.py in {folder}")
    frame_real, frame_gen, diff, tok = [], [], [], {"real": [], "gen": []}
    curv = {"real": [], "gen": []}
    x0 = {s: [] for s in SIGMAS}
    x0_last = []
    for f in files:
        with np.load(f) as x:
            nc = int(x["n_cond"])
            zr, zg = x["z_real"], x["z_gen"]
            L = min(len(zr), len(zg))
            real, gen = zr[nc - 1 : L].astype(np.float32), zg[nc - 1 : L].astype(np.float32)
            shape = (int(x["latent_shape"][0]), L - nc + 1, int(x["latent_shape"][2]), int(x["latent_shape"][3]))
            ar, ag = turn_angles(real), turn_angles(gen)
            if len(ar) == 0 or len(ag) == 0:
                continue
            frame_real.append(ar)
            frame_gen.append(ag)
            diff.append(clip_mean(ag) - clip_mean(ar))
            for key, z in (("real", real), ("gen", gen)):
                loss, angle = token_curvature(z, shape)
                curv[key].append(loss)
                tok[key].append(angle)
            if x["x0_steps"].ndim == 3 and len(x["sigmas"]):
                steps, sigmas = x["x0_steps"], np.asarray(x["sigmas"], float)
                for s in SIGMAS:
                    k = int(np.argmin(np.abs(sigmas - s)))
                    x0[s].append(clip_mean(turn_angles(steps[k][nc - 1 : L].astype(np.float32))))
                x0_last.append(clip_mean(turn_angles(steps[-1][nc - 1 : L].astype(np.float32))))
    diff = np.array(diff)
    row = {
        "clips": len(diff),
        "frame real (deg)": clip_mean(np.concatenate(frame_real)),
        "frame generated (deg)": clip_mean(np.concatenate(frame_gen)),
        "clips straighter than real": float((diff < 0).mean()) if len(diff) else float("nan"),
        "mean difference (deg)": clip_mean(diff),
        "token real (deg)": clip_mean(np.array(tok["real"])),
        "token generated (deg)": clip_mean(np.array(tok["gen"])),
        "curvature loss real": clip_mean(np.array(curv["real"])),
        "curvature loss generated": clip_mean(np.array(curv["gen"])),
        "x0_hat frame at the last step (deg)": clip_mean(np.array(x0_last)),
    }
    for s in SIGMAS:
        row[f"x0_hat frame at sigma {s} (deg)"] = clip_mean(np.array(x0[s]))
    return row


def fmt(column: str, value) -> str:
    if isinstance(value, str):
        return value
    if column == "clips":
        return str(value)
    if column == "clips straighter than real":
        return f"{100 * value:.0f}%"
    if column.startswith("curvature loss"):
        return f"{value:.3f}"
    return f"{value:.1f}"


def table(rows: list[dict]) -> str:
    lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "|".join("---" for _ in COLUMNS) + "|"]
    lines += ["| " + " | ".join(fmt(c, r[c]) for c in COLUMNS) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", help="LABEL=FOLDER, or a folder (its name is the label)")
    ap.add_argument("--out", help="Markdown file to write (default: print only)")
    args = ap.parse_args()
    rows = []
    for item in args.folders:
        label, folder = item.split("=", 1) if "=" in item else (os.path.basename(os.path.normpath(item)), item)
        rows.append({"run": label, **summarize(folder)})
    text = table(rows)
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as fh:
            fh.write(
                "# Turn angles of generated latents per checkpoint\n\nFrames before the last conditioning frame are "
                "left out. frame: one point per latent frame. token: per 2 x 2 latent patch, with the curvature loss "
                "(mean 1 - cos) that training minimises. x0_hat: the denoiser's one-step estimate along the sampling "
                "chain. Written by `scripts/straighten_angles.py`.\n\n" + text
            )
        print(args.out)


if __name__ == "__main__":
    main()
