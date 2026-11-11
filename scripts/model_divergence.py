"""How far trained checkpoints are from the released model, in the units of the kl term of the straightening model.

For N real Bridge training clips, each noised at K noise levels drawn as in training (one seed, so every model sees
exactly the same noised inputs, actions and conditioning frame), every model's one denoising pass gives its velocity
and its tokens leaving block B. Against the released model (the first entry, or --reference), per model:

    out    mean |v_model - v_ref|^2 / mean |v_ref|^2 over frames 1.. (the conditioning frame excepted)
    block  the same for the tokens leaving block B
    main   the model's own training loss on these inputs (NVIDIA's time-weighted squared velocity error)

These are the `kl` values that straighten.py would see for a student at that distance from the teacher, so
beta = main_ref / kl makes the kl term as large as the main loss at that distance. The table gives this beta for
every model, on both placements. A model that collapsed (jobs/jupiter_train.sbatch's alpha 0.3 and 0.4 at 20k) marks
the distance at which the student is lost; a healthy run (the baseline, alpha 0.2) the distance a trust region
should allow.

    python scripts/model_divergence.py --models released=released baseline=.../iter_000020000/model_ema_bf16.pt ... \\
        --n 32 --draws 4 --out $RESULTS_DIR/bridge/divergence.md
"""

from __future__ import annotations

import argparse
import json
import logging
import os

import numpy as np
import torch

from cosmos_latents.cosmos import bridge_actions, load_pipeline, pixel_frames, release_text_encoder
from cosmos_latents.data import list_bridge
from cosmos_latents.video import read_video, to_model_video, usable_length

log = logging.getLogger("divergence")
COLUMNS = ("model", "main", "out", "block", "beta out", "beta block", "out raw", "block raw")


def parse_models(specs: list[str]) -> list[tuple[str, str]]:
    """NAME=PATH entries (PATH a .pt of EMA weights, or `released`) in the order given."""
    out = []
    for s in specs:
        name, _, path = s.partition("=")
        if not path:
            raise SystemExit(f"{s}: give NAME=PATH (PATH a .pt file, or released)")
        if path != "released" and not os.path.isfile(path):
            raise SystemExit(f"{s}: {path} is not a file")
        out.append((name, path))
    return out


def clip_batches(pipe, data: str, n: int, seed: int, resolution: tuple[int, int]) -> list[dict]:
    """Model input batches of N training clips: the 13 frames and the 12 actions of each, with the text embedding of
    the empty prompt computed once (the action model trains with zeros there; what matters is that every model sees
    the same)."""
    model = pipe.model
    n_pix = pixel_frames(model)
    first = None
    batches = []
    for video_path, ann in list_bridge(data, n, seed=seed, split="train"):
        frames = read_video(video_path)
        with open(ann) as fh:
            meta = json.load(fh)
        n_avail = min(len(frames), len(meta["state"]))
        if usable_length(n_avail) < n_pix:
            log.info("skip %s: %d usable frames", os.path.basename(ann), n_avail)
            continue
        video = to_model_video(frames[:n_pix], resolution)
        actions = torch.from_numpy(bridge_actions(meta["state"], meta["continuous_gripper_state"])[: n_pix - 1])
        if first is None:
            first = pipe._get_data_batch_input(
                video=video, prompt="", action=actions, num_conditional_frames=1, use_neg_prompt=False
            )
            release_text_encoder(model)
            batches.append(first)
        else:
            b = dict(first)
            b["video"] = video
            b["action"] = actions.unsqueeze(0).cuda().to(first["action"].dtype)
            batches.append(b)
    if not batches:
        raise SystemExit("no clip long enough")
    return batches


@torch.no_grad()
def noised_inputs(model, batch: dict, draws: int, seed: int) -> list[dict]:
    """`draws` noised versions of one clip: x0, the condition, the noise, the discrete timestep, sigma, x_t and the
    true velocity, drawn as NVIDIA's training step draws them (rectified_flow.sample_train_time)."""
    _, x0, condition = model.get_data_and_condition(dict(batch))
    out = []
    for d in range(draws):
        torch.manual_seed(seed * 1000 + d)
        eps = torch.randn(x0.size(), **model.tensor_kwargs_fp32)
        t = model.rectified_flow.sample_train_time(x0.shape[0]).to(**model.tensor_kwargs_fp32).view(-1, 1)
        timesteps = model.rectified_flow.get_discrete_timestamp(t, model.tensor_kwargs_fp32).view(-1, 1)
        sigmas = model.rectified_flow.get_sigmas(timesteps, model.tensor_kwargs_fp32).view(-1, 1)
        xt, vt = model.rectified_flow.get_interpolation(eps, x0, sigmas)
        out.append(dict(x0=x0, condition=condition, eps=eps, timesteps=timesteps, sigma=sigmas, xt=xt, vt=vt))
    return out


@torch.no_grad()
def denoise_with_block(model, sample: dict, block: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The model's velocity (float32, the conditioning frame replaced by its true velocity, as `denoise` does) and
    the tokens leaving `block` (1-based), as cosmos_latents.straighten reads them."""
    xt, condition, noise = sample["xt"], sample["condition"], sample["eps"]
    xt = xt.to(**model.tensor_kwargs)
    condition_state = condition.gt_frames.type_as(xt)
    if not condition.use_video_condition:
        condition_state = condition_state * 0
    mask = condition.condition_video_input_mask_B_C_T_H_W.repeat(1, xt.shape[1], 1, 1, 1).type_as(xt)
    x_in = condition_state * mask + xt * (1 - mask)
    out, hidden = model.net(
        x_B_C_T_H_W=x_in, timesteps_B_T=sample["timesteps"], intermediate_feature_ids=[block - 1], **condition.to_dict()
    )
    out = out.float()
    if model.config.denoise_replace_gt_frames:
        gt_velocity = noise - condition.gt_frames.type_as(out)
        out = gt_velocity * mask.type_as(out) + out * (1 - mask.type_as(out))
    return out, hidden[0].float()


def main_loss(model, sample: dict, pred: torch.Tensor) -> float:
    """NVIDIA's training loss of one sample: the time-weighted mean squared velocity error."""
    w = model.rectified_flow.train_time_weight(sample["timesteps"].view(-1), model.tensor_kwargs_fp32)
    per = torch.mean((pred - sample["vt"].float()) ** 2, dim=list(range(1, pred.dim())))
    return float(torch.mean(w * per))


def load_weights(model, path: str) -> None:
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state, strict=False)
    torch.cuda.synchronize()


def table(rows: list[dict], block: int, n: int, draws: int) -> str:
    lines = [
        "# Divergence from the released model",
        "",
        "Written by `scripts/model_divergence.py`.",
        "",
        f"{n} training clips, {draws} noise draws each, the same inputs for every model. `main`: the model's own "
        "training loss on them. `out`: mean squared velocity difference to the reference over frames 1.., divided "
        f"by the reference's mean square. `block`: the same for the tokens leaving block {block}. `beta`: the kl "
        "weight that makes the kl term equal to the reference's main loss at that distance (`main_ref / kl`).",
        "",
        "| " + " | ".join(COLUMNS) + " |",
        "|" + "---|" * len(COLUMNS),
    ]
    for r in rows:
        cells = [r["model"], f"{r['main']:.4f}"]
        for key in ("out", "block"):
            cells.append("" if r[key] is None else f"{r[key]:.5f}")
        for key in ("beta out", "beta block"):
            cells.append("" if r[key] is None else f"{r[key]:.3g}")
        for key in ("out raw", "block raw"):
            cells.append("" if r[key] is None else f"{r[key]:.3e}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True, help="NAME=PATH; the first is the reference by default")
    ap.add_argument("--reference", default=None, help="NAME of the reference model (default: the first)")
    ap.add_argument("--n", type=int, default=32, help="training clips")
    ap.add_argument("--draws", type=int, default=4, help="noise levels per clip")
    ap.add_argument("--block", type=int, default=8, help="the block whose tokens are compared, 1-based")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default=os.environ.get("DATA_DIR"))
    ap.add_argument("--resolution", default="256,320")
    ap.add_argument("--out", required=True, help="the markdown table; its .json keeps the numbers")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    models = parse_models(args.models)
    reference = args.reference or models[0][0]
    assert reference in dict(models), f"--reference {reference} is not among the models"
    resolution = tuple(int(v) for v in args.resolution.split(","))

    # the pipeline carries the released weights; every other model is loaded into the same net
    pipe = load_pipeline("robot/action-cond")
    model = pipe.model
    batches = clip_batches(pipe, args.data, args.n, args.seed, resolution)
    samples = [s for i, b in enumerate(batches) for s in noised_inputs(model, b, args.draws, args.seed + i)]
    log.info("%d clips x %d draws = %d samples", len(batches), args.draws, len(samples))

    # the reference first (it is the pipeline's own weights when it is `released`), then every other model into the
    # same net; the reference's outputs are kept, the others are compared sample by sample
    order = [m for m in models if m[0] == reference] + [m for m in models if m[0] != reference]
    assert sum(path == "released" for _, path in models) <= 1, "released can be listed once"
    assert order[0][1] == "released" or all(p != "released" for _, p in order), "released must be the reference"
    ref_v: list[np.ndarray] = []
    ref_h: list[np.ndarray] = []
    rows = []
    for name, path in order:
        if path != "released":
            load_weights(model, path)
        losses, sq_v, sq_h, ref_sq_v, ref_sq_h = [], 0.0, 0.0, 0.0, 0.0
        for i, s in enumerate(samples):
            pred, hidden = denoise_with_block(model, s, args.block)
            losses.append(main_loss(model, s, pred))
            v = pred[:, :, 1:].float().cpu().numpy().ravel()
            h = hidden.cpu().numpy().ravel()
            if name == reference:
                ref_v.append(v)
                ref_h.append(h.astype(np.float16))
            else:
                sq_v += float(np.sum((v - ref_v[i]) ** 2))
                sq_h += float(np.sum((h - ref_h[i].astype(np.float32)) ** 2))
                ref_sq_v += float(np.sum(ref_v[i] ** 2))
                ref_sq_h += float(np.sum(ref_h[i].astype(np.float32) ** 2))
        main = float(np.mean(losses))
        log.info("%s: main loss %.4f", name, main)
        if name == reference:
            ref_main = main
            rows.append(dict(model=name, main=main, **{k: None for k in COLUMNS[2:]}))
            continue
        n_v = sum(v.size for v in ref_v)
        n_h = sum(h.size for h in ref_h)
        out, out_raw = sq_v / max(ref_sq_v, 1e-12), sq_v / n_v
        blk, blk_raw = sq_h / max(ref_sq_h, 1e-12), sq_h / n_h
        rows.append(
            {
                "model": name,
                "main": main,
                "out": out,
                "block": blk,
                "beta out": ref_main / out if out > 0 else None,
                "beta block": ref_main / blk if blk > 0 else None,
                "out raw": out_raw,
                "block raw": blk_raw,
            }
        )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        fh.write(table(rows, args.block, len(batches), args.draws))
    with open(os.path.splitext(args.out)[0] + ".json", "w") as fh:
        meta = dict(rows=rows, reference=reference, block=args.block, clips=len(batches), draws=args.draws)
        json.dump(meta, fh, indent=1)
    print(table(rows, args.block, len(batches), args.draws))


if __name__ == "__main__":
    main()
