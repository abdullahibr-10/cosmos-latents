"""PCA comparison figures from the output of scripts/pca_paths.py (CPU, a minute or two).

Writes into the same folder, per dataset (bridge, maze):
    pca_<dataset>          one PCA per path, turned so that a straight path lies on the dashed line
    pca_shared_<dataset>   one PCA per panel with raw axes, and the distance to the goal over time, with the
                           real gripper or ball motion as reference
and the numbers of both in pca_numbers.csv and pca_shared_numbers.csv:

    python scripts/pca_figures.py $RESULTS_DIR/pca
"""

import argparse
import csv
import logging
import os

from cosmos_latents.comparison import load_paths
from cosmos_latents.data import load_samples
from cosmos_latents.figures import DATASETS, pca_comparison, pca_shared, save_figure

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
    rows, shared_rows = [], []
    for dataset in DATASETS:
        if any(s.dataset == dataset for s in samples):
            fig, r = pca_comparison(samples, paths, dataset)
            save_figure(fig, args.dir, f"pca_{dataset}")
            rows += r
            fig, r = pca_shared(samples, paths, dataset)
            save_figure(fig, args.dir, f"pca_shared_{dataset}")
            shared_rows += r
    write_csv(os.path.join(args.dir, "pca_numbers.csv"), rows)
    write_csv(os.path.join(args.dir, "pca_shared_numbers.csv"), shared_rows)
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
    for r in shared_rows:
        log.info(
            "%-9s %-9s %-31s distance to the goal falls in %5.1f%% of %2d steps (real motion %5.1f%%)",
            r["dataset"],
            r["video"],
            r["panel"],
            r["goal_distance_falls_pct_of_steps"],
            r["steps"],
            r["real_motion_falls_pct_same_frames"],
        )
    log.info("figures and tables in %s", args.dir)


if __name__ == "__main__":
    main()
