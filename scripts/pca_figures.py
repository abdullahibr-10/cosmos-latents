"""PCA comparison figures from the output of scripts/pca_paths.py (CPU, a minute or two).

Reads the videos and model outputs in DIR (the --out folder of pca_paths.py) and writes one folder per dataset into
--out (by default the folder above DIR): bridge/pca and pointmaze/pca, each with

    pca_<dataset>       one row per video, one column per path (real motion, DINOv2, the three Cosmos stages),
                        each path on its own first two principal components with raw axes
    pca_numbers.csv     the numbers of that figure

    python scripts/pca_figures.py $RESULTS_DIR/pca      # -> $RESULTS_DIR/bridge/pca, $RESULTS_DIR/pointmaze/pca
"""

import argparse
import csv
import glob
import logging
import os

from cosmos_latents.comparison import load_paths
from cosmos_latents.data import load_samples
from cosmos_latents.figures import DATASETS, pca_comparison, save_figure

log = logging.getLogger("pca_figures")
FOLDERS = {"bridge": "bridge", "maze": "pointmaze"}  # results folder of each dataset


def write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", help="the --out folder of scripts/pca_paths.py")
    ap.add_argument("--out", help="results folder with one subfolder per dataset (default: the folder above DIR)")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    src = os.path.abspath(args.dir)
    root = args.out or os.path.dirname(src)

    samples = load_samples(os.path.join(src, "videos"))
    paths = load_paths(src, samples, args.device)
    rows, outs = [], []
    for dataset in DATASETS:
        if any(s.dataset == dataset for s in samples):
            out = os.path.join(root, FOLDERS[dataset], "pca")
            fig, r = pca_comparison(samples, paths, dataset)
            save_figure(fig, out, f"pca_{dataset}")
            write_csv(os.path.join(out, "pca_numbers.csv"), r)
            rows += r
            outs.append(os.path.abspath(out))
    # figures this script used to write into DIR itself (before the per-dataset folders)
    if src not in outs:
        for pattern in ("pca_shared_*", "pca_numbers.csv", *(f"pca_{d}.*" for d in DATASETS)):
            for old in glob.glob(os.path.join(src, pattern)):
                os.remove(old)
                log.info("removed %s", old)
    for r in rows:
        every4 = (
            f"{r['mean_turn_angle_every_4th_frame_deg']}°" if r["mean_turn_angle_every_4th_frame_deg"] != "" else ""
        )
        log.info(
            "%-9s %-9s %-31s %3d points %6.1f° %7s  PC1 %4.1f%%  PC2 %4.1f%%",
            r["dataset"],
            r["video"],
            r["panel"],
            r["points"],
            r["mean_turn_angle_deg"],
            every4,
            r["pc1_variance_pct"],
            r["pc2_variance_pct"],
        )
    log.info("figures and numbers in %s", ", ".join(outs))


if __name__ == "__main__":
    main()
