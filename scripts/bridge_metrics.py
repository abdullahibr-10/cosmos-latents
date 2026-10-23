"""Bridge baseline, part 2: score the rollouts of scripts/bridge_eval.py against the real frames (GPU, minutes).

The Cosmos-Predict2.5 report evaluates robot/action-cond on 100 Bridge test episodes "following prior work (Zhu et al.,
2024)", which is IRASim, and reports PSNR 24.95, SSIM 0.85, Latent L2 0.28 and FVD 146 (Table 19). The scores here
follow IRASim's evaluation code (evaluate/compute_psnr_ssim.py, compute_latent_l2.py; FVD from stylegan-v): every
generated frame is compared with the real frame at the same time, frame 0 is left out (the model is given it),
scores are averaged over the frames of an episode and then over episodes.

    psnr        PSNR of the colour frames (skimage, data range 255): IRASim's long-trajectory PSNR
    psnr_gray   PSNR of the grey-scale frames: IRASim's short-trajectory PSNR, computed with its SSIM
    ssim        SSIM of the grey-scale frames (skimage defaults, 7 x 7 window): IRASim's SSIM
    ssim_rgb    SSIM of the colour frames, for comparison
    latent_l2   mean squared difference of the frames' SDXL VAE latents (IRASim's encoder, times its scaling factor;
                the posterior mean here, a sample in IRASim, which differs by noise of about 1e-4)
    fvd         Frechet distance between I3D features (stylegan-v's torchscript I3D, raw logits) of the generated
                and the real clips; one clip per episode (frames 1 to 12K) unless --fvd-frames N cuts N-frame clips

Every score is given for the model ("pred") and for references that check the scoring and bound the model: the real
frames themselves ("gt": PSNR inf, SSIM 1, Latent L2 0, FVD 0), frame 0 held still ("held": a model that does
nothing) and the real frames through the model's VAE ("recon": the best this VAE allows). "nvidia_concat" scores the
video as NVIDIA's benchmark script stitches the chunks (every later chunk starts with its copy of the start frame and
loses its last frame, so frames after the first chunk are one step late), in case the paper scored that video. Means
come with a 95% bootstrap interval over episodes; with several seeds, per seed and for the mean over seeds ("all").

Writes into the rollout folder: metrics_episodes.csv (every episode), metrics_summary.csv, metrics.md (the table) and
fvd_features.npz (for --compare).

    python scripts/bridge_metrics.py --download                                 # once, on a login node
    python scripts/bridge_metrics.py $RESULTS_DIR/bridge/baseline/released
    python scripts/bridge_metrics.py --compare $RESULTS_DIR/bridge/baseline/released .../ours_016000

--compare A B scores B against A on the episodes and seeds both have: the difference of every mean, with a paired 95%
bootstrap interval (B matches A on a score when that interval contains 0), and for FVD the range that the difference
takes when the two models generate alike, from a paired permutation test (B matches A when the difference lies in it).
"""

import argparse
import csv
import glob
import logging
import os

import numpy as np
import torch

log = logging.getLogger("bridge_metrics")

SDXL_VAE = "stabilityai/stable-diffusion-xl-base-1.0"  # subfolder vae: IRASim's Latent L2 encoder
I3D_URL = "https://www.dropbox.com/s/ge9e5ujwgetktms/i3d_torchscript.pt?dl=1"  # stylegan-v's FVD network
PAPER = {"psnr": 24.95, "ssim": 0.85, "latent_l2": 0.28, "fvd": 146.0}  # Cosmos-Predict2.5 report, Table 19
SCORES = ("psnr", "psnr_gray", "ssim", "ssim_rgb", "latent_l2")
SEEDED = ("pred", "nvidia_concat")  # the model's videos; the references do not depend on the seed
REFERENCES = ("recon", "held", "gt")


def i3d_path() -> str:
    return os.path.join(os.environ.get("TORCH_HOME", os.path.expanduser("~/.cache/torch")), "fvd", "i3d_torchscript.pt")


def download() -> None:
    from diffusers import AutoencoderKL

    AutoencoderKL.from_pretrained(SDXL_VAE, subfolder="vae")
    log.info("SDXL VAE in the Hugging Face cache")
    if not os.path.exists(i3d_path()):
        os.makedirs(os.path.dirname(i3d_path()), exist_ok=True)
        torch.hub.download_url_to_file(I3D_URL, i3d_path())
    log.info("I3D: %s", i3d_path())


class LatentEncoder:
    """SDXL VAE: frames [T, H, W, 3] uint8 -> latents [T, 4, H/8, W/8] (posterior mean times the scaling factor)."""

    def __init__(self, device: str):
        from diffusers import AutoencoderKL

        self.vae = AutoencoderKL.from_pretrained(SDXL_VAE, subfolder="vae", local_files_only=True)
        self.vae = self.vae.to(device).eval()  # float32: the SDXL VAE overflows in float16
        self.scale = self.vae.config.scaling_factor
        self.device = device

    @torch.no_grad()
    def __call__(self, frames: np.ndarray) -> torch.Tensor:
        out = []
        for s in range(0, len(frames), 16):
            x = torch.from_numpy(frames[s : s + 16]).permute(0, 3, 1, 2).to(self.device, torch.float32) / 127.5 - 1
            out.append(self.vae.encode(x).latent_dist.mean.mul(self.scale).cpu())
        return torch.cat(out)


class VideoFeatures:
    """I3D (Kinetics-400) as in stylegan-v's FVD: clip [T, H, W, 3] uint8 -> 400 raw logits."""

    def __init__(self, device: str):
        if not os.path.exists(i3d_path()):
            raise FileNotFoundError(f"{i3d_path()} missing: run this script with --download on a login node")
        self.net = torch.jit.load(i3d_path(), map_location=device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, clips: list[np.ndarray]) -> np.ndarray:
        feats = []
        for c in clips:
            x = torch.from_numpy(np.ascontiguousarray(c)).permute(3, 0, 1, 2)[None].contiguous().to(self.device)
            feats.append(self.net(x, rescale=True, resize=True, return_features=True).cpu().numpy())
        return np.concatenate(feats).astype(np.float64)


def frames_of(x) -> dict[str, np.ndarray]:
    """Frames 1 to 12K of the model, the references and the real video (frame 0 is given to the model)."""
    chunks, gt = x["chunks"], x["gt"]
    out = {
        "gt": gt[1:],
        "pred": np.concatenate([c[1:] for c in chunks]),
        "nvidia_concat": np.concatenate([chunks[0]] + [c[:-1] for c in chunks[1:]])[1:],
        "held": np.repeat(gt[:1], len(gt) - 1, axis=0),
    }
    if "recon" in x.files:
        out["recon"] = x["recon"][1:]
    return out


def pixel_scores(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    """Per-frame PSNR and SSIM (colour and grey scale, IRASim's skimage calls), averaged over the frames."""
    import cv2
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity

    s = {k: [] for k in SCORES if k != "latent_l2"}
    for a, b in zip(pred, gt):
        ga, gb = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), cv2.cvtColor(b, cv2.COLOR_RGB2GRAY)
        same = np.array_equal(a, b)
        s["psnr"].append(np.inf if same else peak_signal_noise_ratio(b, a, data_range=255))
        s["psnr_gray"].append(np.inf if np.array_equal(ga, gb) else peak_signal_noise_ratio(gb, ga, data_range=255))
        s["ssim"].append(structural_similarity(ga, gb, data_range=255))
        s["ssim_rgb"].append(structural_similarity(a, b, channel_axis=-1, data_range=255))
    return {k: float(np.mean(v)) for k, v in s.items()}


def clips_of(frames: np.ndarray, n: int) -> list[np.ndarray]:
    """One clip of all frames (n = 0) or consecutive n-frame clips, the rest dropped."""
    return [frames] if n == 0 else [frames[i : i + n] for i in range(0, len(frames) - n + 1, n)]


def frechet(a: np.ndarray, b: np.ndarray) -> float:
    """Frechet distance between Gaussians fit to two feature sets [N, D] (population covariance, as stylegan-v):
    |mean_a - mean_b|^2 + tr(Sa) + tr(Sb) - 2 tr(sqrtm(Sa Sb)).

    tr(sqrtm(Sa Sb)) is the sum of the square roots of the eigenvalues of Sa Sb. With fewer clips than features these
    are the squared singular values of the centred cross products A B^T / sqrt(Na Nb), so an SVD of an [Na, Nb] matrix
    replaces the matrix square root of a D x D matrix, which is slow and inexact when the covariances are singular."""
    ca, cb = a - a.mean(0), b - b.mean(0)
    if min(len(a), len(b)) < a.shape[1]:
        cross = np.linalg.svd(ca @ cb.T, compute_uv=False).sum() / np.sqrt(len(a) * len(b))
    else:
        eig = np.linalg.eigvals((ca.T @ ca / len(a)) @ (cb.T @ cb / len(b)))
        cross = np.sqrt(np.clip(eig.real, 0, None)).sum()
    spread = np.square(ca).sum() / len(a) + np.square(cb).sum() / len(b)
    return float(np.square(a.mean(0) - b.mean(0)).sum() + spread - 2 * cross)


class Features:
    """I3D features of clips with the episode (index) each clip comes from, for FVD and its bootstrap."""

    def __init__(self, episode: np.ndarray, features: np.ndarray, n_episodes: int):
        self.episode, self.features = episode, features
        self.rows = [np.flatnonzero(episode == i) for i in range(n_episodes)]

    def take(self, episodes: np.ndarray) -> np.ndarray:
        return self.features[np.concatenate([self.rows[i] for i in episodes])]


def fvd_with_spread(fake: Features, real: Features, n_episodes: int, draws: int, rng) -> tuple[float, float]:
    """FVD on all episodes, and its standard deviation over episodes drawn again with replacement. A percentile
    interval would mislead here: repeated clips make a redrawn set less varied, which raises FVD, so the redrawn
    values sit above the estimate. The same bias shifts the difference between two models, more so for the worse
    one, so --compare tests FVD with a paired permutation instead (fvd_difference)."""
    every = np.arange(n_episodes)
    value = frechet(fake.take(every), real.take(every))
    if draws == 0:
        return value, np.nan
    boot = [frechet(fake.take(i), real.take(i)) for i in rng.integers(0, n_episodes, size=(draws, n_episodes))]
    return value, float(np.std(boot))


def fvd_difference(a: list[np.ndarray], b: list[np.ndarray], real: np.ndarray, draws: int, rng):
    """FVD of models A and B against the real clips, and the 95% range of FVD(B) - FVD(A) when A and B generate alike.

    a[k] and b[k] are the I3D features of the clips that A and B made for the same episode and seed. If the two models
    generate alike, swapping a[k] and b[k] changes nothing, so the differences over random swaps show how far
    FVD(B) - FVD(A) spreads from chance alone (a paired permutation test). Every swap keeps all clips once, so the
    upward bias of redrawn sets with repeated clips does not enter."""
    fvd_a, fvd_b = frechet(np.concatenate(a), real), frechet(np.concatenate(b), real)
    diffs = []
    for _ in range(draws):
        swap = rng.random(len(a)) < 0.5
        a2 = [y if s else x for x, y, s in zip(a, b, swap)]
        b2 = [x if s else y for x, y, s in zip(a, b, swap)]
        diffs.append(frechet(np.concatenate(b2), real) - frechet(np.concatenate(a2), real))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return fvd_a, fvd_b, float(lo), float(hi)


def mean_with_interval(values: np.ndarray, draws: int, rng) -> tuple[float, float, float]:
    finite = values[np.isfinite(values)]
    if len(finite) < len(values):  # PSNR of identical frames is inf
        return np.inf, np.inf, np.inf
    boot = values[rng.integers(0, len(values), size=(draws, len(values)))].mean(1)
    return float(values.mean()), *np.percentile(boot, [2.5, 97.5])


def episode_key(e: str):
    return (0, int(e), "") if e.isdigit() else (1, 0, e)


def seed_dirs(run: str) -> list[tuple[str, str]]:
    found = [(os.path.basename(d)[4:], d) for d in glob.glob(os.path.join(run, "seed*")) if os.path.isdir(d)]
    return sorted(found, key=lambda s: int(s[0]) if s[0].isdigit() else s[0])


def score_run(run: str, device: str, fvd_frames: int) -> tuple[list[dict], dict[str, Features], list[str]]:
    """Per-episode scores of every seed and reference, and the I3D features, on the episodes all seeds have."""
    seeds = seed_dirs(run)
    if not seeds:
        raise FileNotFoundError(f"no seed* folders in {run}")
    have = [{os.path.basename(f)[:-4] for f in glob.glob(os.path.join(d, "*.npz"))} for _, d in seeds]
    episodes = sorted(set.intersection(*have), key=episode_key)
    if len(episodes) < max(map(len, have)):
        log.warning("%d episodes are in every seed folder; the others are left out", len(episodes))
    log.info("%s: %d episodes, seeds %s", run, len(episodes), ", ".join(s for s, _ in seeds))
    vae, i3d = LatentEncoder(device), VideoFeatures(device)
    rows, feats, gt_latents = [], {}, {}

    def add_features(key: str, index: int, frames: np.ndarray) -> None:
        f = i3d(clips_of(frames, fvd_frames))
        old = feats.get(key, (np.zeros(0, int), np.zeros((0, f.shape[1]))))
        feats[key] = (np.concatenate([old[0], np.full(len(f), index)]), np.concatenate([old[1], f]))

    for k, (seed, folder) in enumerate(seeds):
        for index, episode in enumerate(episodes):
            with np.load(os.path.join(folder, f"{episode}.npz")) as x:
                frames = frames_of(x)
            if episode not in gt_latents:
                gt_latents[episode] = vae(frames["gt"])
                add_features("gt", index, frames["gt"])
            for method in SEEDED + (REFERENCES if k == 0 else ()):
                if method not in frames:
                    continue
                s = pixel_scores(frames[method], frames["gt"])
                diff = vae(frames[method]) - gt_latents[episode] if method != "gt" else torch.zeros(1)
                s["latent_l2"] = float(diff.square().mean())
                tag = seed if method in SEEDED else "-"
                rows.append({"seed": tag, "method": method, "episode": episode, "frames": len(frames["gt"]), **s})
                if method != "gt":
                    add_features(f"{method}_seed{seed}" if method in SEEDED else method, index, frames[method])
            log.info("seed %s: %d/%d episode %s scored", seed, index + 1, len(episodes), episode)
    n = len(episodes)
    return rows, {k: Features(e, f, n) for k, (e, f) in feats.items()}, episodes


def summarize(rows: list[dict], feats: dict[str, Features], episodes: list[str], draws: int, fvd_draws: int):
    """Mean and 95% interval of every score, per seed and over seeds, and FVD, for the model and the references."""
    rng = np.random.default_rng(0)
    n = len(episodes)
    position = {e: i for i, e in enumerate(episodes)}
    groups: dict[tuple[str, str], np.ndarray] = {}
    for r in rows:
        key = (r["seed"], r["method"])
        groups.setdefault(key, np.full((n, len(SCORES)), np.nan))[position[r["episode"]]] = [r[s] for s in SCORES]
    seeds = sorted({s for s, _ in groups if s != "-"}, key=lambda s: int(s) if s.isdigit() else s)
    out = []

    def add(seed: str, method: str, table: np.ndarray, fake: Features | None) -> None:
        row = {"seed": seed, "method": method, "episodes": n}
        for j, score in enumerate(SCORES):
            row[score], row[f"{score}_lo"], row[f"{score}_hi"] = mean_with_interval(table[:, j], draws, rng)
        if fake is None:  # the real clips against themselves
            row["fvd"], row["fvd_sd"] = 0.0, 0.0
        else:
            row["fvd"], row["fvd_sd"] = fvd_with_spread(fake, feats["gt"], n, fvd_draws, rng)
        out.append(row)

    for method in SEEDED:
        per_seed = [(s, groups[(s, method)]) for s in seeds if (s, method) in groups]
        if len(per_seed) > 1:
            pooled = Features(
                np.concatenate([feats[f"{method}_seed{s}"].episode for s, _ in per_seed]),
                np.concatenate([feats[f"{method}_seed{s}"].features for s, _ in per_seed]),
                n,
            )
            add("all", method, np.mean([t for _, t in per_seed], axis=0), pooled)
        for s, table in per_seed:
            add(s, method, table, feats[f"{method}_seed{s}"])
    for method in REFERENCES:
        if ("-", method) in groups:
            add("-", method, groups[("-", method)], None if method == "gt" else feats[method])
    return out


def fmt(row: dict, score: str) -> str:
    if score == "fvd":
        return f"{row['fvd']:.1f}" + (f" ± {row['fvd_sd']:.1f}" if np.isfinite(row["fvd_sd"]) else "")
    v, lo, hi = row[score], row[f"{score}_lo"], row[f"{score}_hi"]
    digits = 3 if score in ("ssim", "ssim_rgb", "latent_l2") else 2
    if not np.isfinite(v):
        return "inf"
    return f"{v:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def write_report(run: str, rows: list[dict], summary: list[dict], feats: dict[str, Features], fvd_frames: int):
    with open(os.path.join(run, "metrics_episodes.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(run, "metrics_summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    np.savez_compressed(
        os.path.join(run, "fvd_features.npz"),
        **{f"{k}__episode": f.episode for k, f in feats.items()},
        **{f"{k}__features": f.features for k, f in feats.items()},
    )
    head = ["seed", "method", "PSNR", "SSIM", "Latent L2", "FVD", "PSNR grey", "SSIM colour"]
    lines = [
        f"# Bridge evaluation: {os.path.basename(os.path.normpath(run))}\n",
        f"{summary[0]['episodes']} test episodes; frame 0 left out; mean [95% bootstrap interval over episodes]. "
        f"FVD on {'whole rollouts' if fvd_frames == 0 else f'{fvd_frames}-frame clips'}, ± its spread over redrawn "
        "episodes (FVD over few clips is biased upwards; compare models with --compare). Written by "
        "`scripts/bridge_metrics.py`.\n",
        "| " + " | ".join(head) + " |",
        "|" + "---|" * len(head),
        f"| | paper (Table 19) | {PAPER['psnr']} | {PAPER['ssim']} | {PAPER['latent_l2']} | {PAPER['fvd']:.0f} | | |",
    ]
    for r in summary:
        cells = [r["seed"], r["method"]] + [fmt(r, s) for s in ("psnr", "ssim", "latent_l2", "fvd", "psnr_gray")]
        lines.append("| " + " | ".join([*cells, fmt(r, "ssim_rgb")]) + " |")
    lines += [
        "",
        "pred: the model. nvidia_concat: the model's chunks stitched as NVIDIA's benchmark script does. recon: the "
        "real frames through the model's VAE (best case). held: frame 0 held still (a model that does nothing). gt: "
        "the real frames (checks the scoring).",
    ]
    with open(os.path.join(run, "metrics.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    log.info("\n%s", "\n".join(lines[2:-2]))


def load_features(run: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    with np.load(os.path.join(run, "fvd_features.npz")) as f:
        keys = {k.rsplit("__", 1)[0] for k in f.files}
        return {k: (f[f"{k}__episode"], f[f"{k}__features"]) for k in keys}


def read_rows(run: str) -> list[dict]:
    with open(os.path.join(run, "metrics_episodes.csv"), newline="") as fh:
        return list(csv.DictReader(fh))


def compare(a: str, b: str, draws: int) -> None:
    """B against A on their common episodes and seeds: difference of the model's means, with a paired interval."""
    ra, rb = read_rows(a), read_rows(b)
    seeds = sorted({r["seed"] for r in ra if r["method"] == "pred"} & {r["seed"] for r in rb if r["method"] == "pred"})
    eps = sorted(
        {r["episode"] for r in ra if r["method"] == "pred"} & {r["episode"] for r in rb if r["method"] == "pred"},
        key=episode_key,
    )
    if not seeds or not eps:
        log.warning("%s and %s have no episodes and seeds in common; nothing to compare", a, b)
        return

    def table(rows):  # [episodes, scores], mean over the common seeds
        t = np.zeros((len(eps), len(SCORES)))
        pos = {e: i for i, e in enumerate(eps)}
        for r in rows:
            if r["method"] == "pred" and r["seed"] in seeds and r["episode"] in pos:
                t[pos[r["episode"]]] += [float(r[s]) / len(seeds) for s in SCORES]
        return t

    ta, tb = table(ra), table(rb)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(eps), size=(draws, len(eps)))
    name_a, name_b = os.path.basename(os.path.normpath(a)), os.path.basename(os.path.normpath(b))
    lines = [
        f"# Bridge evaluation: {name_b} against {name_a}\n",
        f"{len(eps)} common episodes, seeds {', '.join(seeds)}. Difference = B - A. For the mean scores the 95% "
        "interval is a paired bootstrap over episodes, and B matches A when it contains 0. For FVD it is the range of "
        "B - A when the two models generate alike (paired permutation test), and B matches A when B - A lies in it.\n",
        "| score | A | B | B - A | 95% interval | B matches A |",
        "|---|---|---|---|---|---|",
    ]
    for j, s in enumerate(SCORES):
        d = tb[:, j] - ta[:, j]
        lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
        lines.append(
            f"| {s} | {ta[:, j].mean():.4f} | {tb[:, j].mean():.4f} | {d.mean():+.4f} | "
            f"[{lo:+.4f}, {hi:+.4f}] | {'yes' if lo <= 0 <= hi else 'no'} |"
        )
    fa, fb = load_features(a), load_features(b)
    ia = {e: i for i, e in enumerate(sorted({r["episode"] for r in ra}, key=episode_key))}
    ib = {e: i for i, e in enumerate(sorted({r["episode"] for r in rb}, key=episode_key))}

    def clips(feats, index, key):  # I3D features of one run's clips, one array per common episode
        episode, features = feats[key]
        return [features[episode == index[e]] for e in eps]

    real = np.concatenate(clips(fa, ia, "gt"))
    model_a = [c for s in seeds for c in clips(fa, ia, f"pred_seed{s}")]  # paired: same seed and episode
    model_b = [c for s in seeds for c in clips(fb, ib, f"pred_seed{s}")]
    fvd_a, fvd_b, lo, hi = fvd_difference(model_a, model_b, real, draws, rng)
    d = fvd_b - fvd_a
    lines.append(
        f"| fvd | {fvd_a:.1f} | {fvd_b:.1f} | {d:+.1f} | [{lo:+.1f}, {hi:+.1f}] | {'yes' if lo <= d <= hi else 'no'} |"
    )
    path = os.path.join(b, f"compare_with_{name_a}.md")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    log.info("\n%s\n%s", "\n".join(lines[2:]), path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", nargs="?", help="rollout folder of scripts/bridge_eval.py (with seed* inside)")
    ap.add_argument("--download", action="store_true", help="fetch the SDXL VAE and the I3D network, then stop")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"), help="score run B against run A")
    ap.add_argument("--fvd-frames", type=int, default=0, help="FVD clip length; 0: one clip of the whole rollout")
    ap.add_argument("--bootstrap", type=int, default=2000, help="bootstrap draws of the means")
    ap.add_argument("--fvd-bootstrap", type=int, default=200, help="bootstrap draws of FVD (0: no interval)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.download:
        download()
        return
    if args.compare:
        compare(*args.compare, args.bootstrap)
        return
    if not args.run:
        ap.error("give a rollout folder, --compare A B or --download")
    rows, feats, episodes = score_run(args.run, args.device, args.fvd_frames)
    summary = summarize(rows, feats, episodes, args.bootstrap, args.fvd_bootstrap)
    write_report(args.run, rows, summary, feats, args.fvd_frames)


if __name__ == "__main__":
    main()
