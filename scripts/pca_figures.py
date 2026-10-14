"""PCA comparison figures from the output of scripts/pca_paths.py (CPU, a minute or two).

Writes pca_bridge.{png,pdf}, pca_maze.{png,pdf} and pca_numbers.csv into the same folder:

    python scripts/pca_figures.py $RESULTS_DIR/pca
"""

import argparse
import csv
import logging
import os

from cosmos_latents.comparison import load_paths
from cosmos_latents.data import load_samples
from cosmos_latents.figures import DATASETS, pca_comparison, save_figure

log = logging.getLogger("pca_figures")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", help="the --out folder of scripts/pca_paths.py")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    samples = load_samples(os.path.join(args.dir, "videos"))
    paths = load_paths(args.dir, samples, args.device)
    rows = []
    for dataset in DATASETS:
        if any(s.dataset == dataset for s in samples):
            fig, r = pca_comparison(samples, paths, dataset)
            save_figure(fig, args.dir, f"pca_{dataset}")
            rows += r
    with open(os.path.join(args.dir, "pca_numbers.csv"), "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        every4 = (
            f"{r['mean_turn_angle_every_4th_frame_deg']}°" if r["mean_turn_angle_every_4th_frame_deg"] != "" else ""
        )
        log.info(
            "%-9s %-9s %-31s %3d points %6.1f° %7s  2-D keeps %4.1f%%",
            r["dataset"],
            r["video"],
            r["panel"],
            r["points"],
            r["mean_turn_angle_deg"],
            every4,
            r["pca2_variance_kept_pct"],
        )
    log.info("figures and pca_numbers.csv in %s", args.dir)


if __name__ == "__main__":
    main()
