"""PCA comparison figures from the output of scripts/pca_paths.py (CPU, a minute or two).

Writes into the same folder, per dataset (bridge, maze):
    pca_<dataset>          one row per video, one column per path (real motion, DINOv2, the three Cosmos stages),
                           each path on its own first two principal components with raw axes
and the numbers in pca_numbers.csv:

    python scripts/pca_figures.py $RESULTS_DIR/pca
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


def write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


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
    write_csv(os.path.join(args.dir, "pca_numbers.csv"), rows)
    # outputs of the shared-PCA and distance-to-goal figure, which this script no longer makes
    for old in glob.glob(os.path.join(args.dir, "pca_shared_*")):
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
    log.info("figures and tables in %s", args.dir)


if __name__ == "__main__":
    main()
