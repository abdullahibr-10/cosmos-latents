"""Bridge baseline: how far training moved the weights of the network from the start checkpoint (no rollouts).

Our runs and NVIDIA's released robot/action-cond fine-tune the same network from the start checkpoint of the Bridge
recipe. NVIDIA's optimizer (torch AdamW, weight decay on every parameter) multiplies each weight by
(1 - lr * weight_decay) at every step, in addition to the gradient step. A tensor whose gradient is always 0 keeps only
this, so it ends as a * S, with S its value in the start checkpoint and -ln a the sum of lr * weight_decay over the
steps of the run. The Bridge data gives the network a text embedding of zeros, so most cross-attention weights get no
gradient: such "clock" tensors measure the amount of training of each run, and they are a scaled copy of S only if the
run started from S.

Per tensor and model X, with S the start checkpoint (its EMA weights when it has them, as the models are EMA weights):
    a       <X, S> / <S, S>, the scale of S that fits X best
    resid   |X - a S| / |X|, what the scaled S leaves unexplained (bfloat16 rounding alone gives about 0.003)
    change  |X - S| / |S|
Clock tensors: at least 1024 values, and resid < 0.01 in every model except the released one (our runs, whose recipe
is known). Tensors that the fine-tuned network adds (the action embedders) are left out.

    python scripts/bridge_weights.py --out $RESULTS_DIR/bridge/baseline/weights.md released=released \
        2b_bridge_accum2=.../2b_bridge_accum2/checkpoints/iter_000016000/model_ema_bf16.pt
A model is NAME=PATH, PATH a .pt file or a distributed checkpoint folder; "released" is NVIDIA's robot/action-cond.
--start "recipe" (default) is the start checkpoint of the recipe; both through NVIDIA's checkpoint registry.
"""

import argparse
import logging
import math
import os
import re
import tempfile

import numpy as np
import torch

log = logging.getLogger("bridge_weights")

# checkpoint.load_path of the Bridge recipe (cosmos_predict2/experiments/base/action.py, since NVIDIA's PR #133)
RECIPE_START = (
    "s3://bucket/cosmos_diffusion_v2/official_runs_text2world/Stage-c_pt_4-reason_embeddings-v1p1-Index-26-Size-2B-"
    "Res-720-Fps-16-Note-T2V_high_sigma_loss_reweighted/checkpoints/iter_000010000/model"
)
RELEASED = "2B/robot/action-cond"
NEW = ("action_embedder",)  # tensors of the fine-tuned network only
CLOCK_RESID = 0.01
CLOCK_SIZE = 1024
# The recipe's optimizer and schedule: lr 32e-5 (action.py), weight decay 0.1 (action.py), LambdaLinearScheduler of the
# parent experiment (f_start 1e-6, warm-up 100 steps to f_max 0.99, then linear towards f_min 0.4 over 400,000 steps).
RECIPE = dict(lr=32e-5, weight_decay=0.1, f_start=1e-6, f_max=0.99, f_min=0.4, warm_up=100, cycle=400_000)


def recipe_decay(steps: int, r: dict = RECIPE) -> float:
    """-ln of the factor that weight decay alone gives a weight after `steps` steps of the recipe."""
    n = np.arange(steps, dtype=np.float64)
    warm = (r["f_max"] - r["f_start"]) / r["warm_up"] * n + r["f_start"]
    main = r["f_min"] + (r["f_max"] - r["f_min"]) * (r["cycle"] - n) / (r["cycle"] - r["warm_up"])
    f = np.where(n < r["warm_up"], warm, main)
    return float(-np.log1p(-r["lr"] * r["weight_decay"] * f).sum())


def local_path(spec: str) -> str:
    """`spec`, or for "recipe" and "released" the local copy from NVIDIA's checkpoint registry (fetched if needed)."""
    if spec not in ("recipe", "released"):
        return spec
    import cosmos_predict2.config  # noqa: F401  (registers NVIDIA's checkpoints)
    from cosmos_predict2._src.imaginaire.utils.checkpoint_db import download_checkpoint

    if spec == "released":
        from cosmos_predict2.config import MODEL_CHECKPOINTS, MODEL_KEYS

        return MODEL_CHECKPOINTS[MODEL_KEYS[RELEASED]].download()
    return download_checkpoint(RECIPE_START)


def flat(tree: dict, prefix: str = "") -> dict[str, torch.Tensor]:
    """The floating-point tensors of a (nested) state dict, by dotted name."""
    out = {}
    for k, v in tree.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{prefix}{k}."))
        elif torch.is_tensor(v) and v.is_floating_point():
            out[f"{prefix}{k}"] = v
    return out


def load(path: str) -> dict[str, torch.Tensor]:
    """A .pt file, or a distributed checkpoint folder (as torch.distributed.checkpoint.format_utils reads it), also
    one that holds it in model/ (a training checkpoint iter_*, or the recipe's start checkpoint)."""
    if not os.path.isdir(path):
        return flat(torch.load(path, map_location="cpu", weights_only=False))
    if not os.path.exists(os.path.join(path, ".metadata")) and os.path.exists(os.path.join(path, "model", ".metadata")):
        path = os.path.join(path, "model")
    sd: dict = {}
    try:
        from torch.distributed.checkpoint import FileSystemReader
        from torch.distributed.checkpoint.default_planner import _EmptyStateDictLoadPlanner
        from torch.distributed.checkpoint.state_dict_loader import _load_state_dict

        _load_state_dict(sd, storage_reader=FileSystemReader(path), planner=_EmptyStateDictLoadPlanner(), no_dist=True)
    except ImportError:  # the functions behind dcp_to_torch_save moved: go through a temporary file
        from torch.distributed.checkpoint.format_utils import dcp_to_torch_save

        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
            dcp_to_torch_save(path, os.path.join(tmp, "model.pt"))
            sd = torch.load(os.path.join(tmp, "model.pt"), map_location="cpu", weights_only=False)
    return flat(sd)


def network(sd: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """(weights, EMA weights) of the network, by name without the "net." / "net_ema." prefix."""
    reg = {k[len("net.") :]: v for k, v in sd.items() if k.startswith("net.")}
    ema = {k[len("net_ema.") :]: v for k, v in sd.items() if k.startswith("net_ema.")}
    if not reg and not ema:  # a bare network state dict
        reg = dict(sd)
    return reg, ema


def group(name: str) -> str:
    return re.sub(r"blocks\.\d+\.", "blocks.*.", name)


def tensor_stats(start: dict, models: dict[str, dict]) -> tuple[list[dict], dict]:
    """Per tensor: the norms and dot products in float64; and the sums over all tensors (dot products of every pair)."""
    names = sorted(set.intersection(*(set(m) for m in models.values())) & set(start))
    names = [
        n for n in names if not any(w in n for w in NEW) and start[n].shape == next(iter(models.values()))[n].shape
    ]
    keys = list(models)
    rows, total = [], {"ss": 0.0, **{(a, b): 0.0 for a in keys for b in keys}, **{(a, "s"): 0.0 for a in keys}}
    for name in names:
        s = start[name].reshape(-1).double()
        if not all(models[k][name].shape == start[name].shape for k in keys):
            continue
        x = {k: models[k][name].reshape(-1).double() for k in keys}
        ss = float(s @ s)
        row = {"name": name, "group": group(name), "size": s.numel(), "ss": ss}
        for i, a in enumerate(keys):
            row[(a, "s")] = float(x[a] @ s)
            for b in keys[i:]:
                row[(a, b)] = row[(b, a)] = float(x[a] @ x[b])
        rows.append(row)
        total["ss"] += ss
        for a in keys:
            total[(a, "s")] += row[(a, "s")]
            for b in keys:
                total[(a, b)] += row[(a, b)]
    return rows, total


def fit(row: dict, k: str) -> dict:
    """a, resid, change and norm ratio of model k in one tensor (or in the sums over all tensors)."""
    ss, xs, xx = row["ss"], row[(k, "s")], row[(k, k)]
    if ss <= 0 or xx <= 0:
        return dict(a=math.nan, resid=math.nan, change=math.nan, ratio=math.nan)
    a = xs / ss
    resid = math.sqrt(max(xx - xs * xs / ss, 0.0) / xx)
    change = math.sqrt(max(xx - 2 * xs + ss, 0.0) / ss)
    return dict(a=a, resid=resid, change=change, ratio=math.sqrt(xx / ss))


def change_cos(row: dict, a: str, b: str) -> float:
    """Cosine between the changes X_a - S and X_b - S."""
    dot = row[(a, b)] - row[(a, "s")] - row[(b, "s")] + row["ss"]
    na = row[(a, a)] - 2 * row[(a, "s")] + row["ss"]
    nb = row[(b, b)] - 2 * row[(b, "s")] + row["ss"]
    return dot / math.sqrt(na * nb) if na > 0 and nb > 0 else math.nan


def distance(row: dict, a: str, b: str) -> float:
    """|X_a - X_b| / |S|."""
    return math.sqrt(max(row[(a, a)] - 2 * row[(a, b)] + row[(b, b)], 0.0) / row["ss"])


def clocks(rows: list[dict], known: list[str]) -> list[dict]:
    return [
        r for r in rows if r["size"] >= CLOCK_SIZE and known and all(fit(r, k)["resid"] < CLOCK_RESID for k in known)
    ]


def report(rows: list[dict], total: dict, keys: list[str], start_desc: str) -> list[str]:
    known = [k for k in keys if k != "released"]
    clock = clocks(rows, known)
    lines = [
        "# Bridge baseline: weights against the start checkpoint\n",
        f"Start checkpoint: {start_desc}. {len(rows)} tensors in every model, {sum(r['size'] for r in rows):,} values "
        f"(action embedders left out). Clock tensors (at least {CLOCK_SIZE} values, resid < {CLOCK_RESID} in "
        f"{', '.join(known) or 'no model'}): {len(clock)}, "
        f"{sum(r['size'] for r in clock):,} values. Written by `scripts/bridge_weights.py`.\n",
        "The recipe (lr 32e-5, weight decay 0.1, its schedule) gives a sum of lr x weight decay of "
        + ", ".join(f"{recipe_decay(n):.3f} after {n // 1000}k" for n in (4000, 8000, 12000, 16000))
        + " steps. On clock tensors, -ln a is this sum for each model.\n",
        "| model | clock: -ln a (median) | clock: resid (median) | all: change | all: norm ratio |",
        "|---|---|---|---|---|",
    ]
    for k in keys:
        fc = [fit(r, k) for r in clock]
        la = np.median([-math.log(f["a"]) for f in fc if f["a"] > 0]) if fc else math.nan
        rs = np.median([f["resid"] for f in fc]) if fc else math.nan
        ft = fit(total, k)
        lines.append(f"| {k} | {la:.4f} | {rs:.4f} | {ft['change']:.4f} | {ft['ratio']:.4f} |")
    if clock:
        lines += [
            "",
            "Clock tensors by module: "
            + ", ".join(
                f"{g} ({n})"
                for g, n in sorted({(r["group"], sum(q["group"] == r["group"] for q in clock)) for r in clock})
            )
            + ".",
        ]
    lines += [
        "",
        "Between models, over all tensors: |X_a - X_b| / |S| above the diagonal, cosine between the changes "
        "X_a - S and X_b - S below it.\n",
        "| | " + " | ".join(keys) + " |",
        "|---|" + "---|" * len(keys),
    ]
    for i, a in enumerate(keys):
        cells = []
        for j, b in enumerate(keys):
            cells.append(
                "" if i == j else f"{distance(total, a, b):.4f}" if j > i else f"{change_cos(total, a, b):.3f}"
            )
        lines.append(f"| {a} | " + " | ".join(cells) + " |")
    groups = sorted({r["group"] for r in rows}, key=lambda g: -sum(r["size"] for r in rows if r["group"] == g))
    for title, field, digits in (
        ("a (median)", "a", 4),
        ("resid (median)", "resid", 4),
        ("change (median)", "change", 4),
    ):
        lines += [
            "",
            f"Per module, {title}:\n",
            "| module | tensors | " + " | ".join(keys) + " |",
            "|---|---|" + "---|" * len(keys),
        ]
        for g in groups:
            rs = [r for r in rows if r["group"] == g]
            vals = [np.median([fit(r, k)[field] for r in rs]) for k in keys]
            lines.append(f"| {g} | {len(rs)} | " + " | ".join(f"{v:.{digits}f}" for v in vals) + " |")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+", metavar="NAME=PATH", help='models to compare; PATH "released" for NVIDIA\'s')
    ap.add_argument("--start", default="recipe", help='start checkpoint: "recipe" (default), a .pt file or a folder')
    ap.add_argument("--out", required=True, help="Markdown report to write")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    torch.set_grad_enabled(False)

    specs = dict(m.split("=", 1) for m in args.models)
    start_path = local_path(args.start)
    log.info("start checkpoint %s", start_path)
    reg, ema = network(load(start_path))
    start, start_desc = (ema, "its EMA weights") if ema else (reg, "its weights")
    if ema and reg:  # how far the start checkpoint's EMA weights are from its weights
        common = [n for n in ema if n in reg and ema[n].shape == reg[n].shape]
        d = sum(float((ema[n].double() - reg[n].double()).pow(2).sum()) for n in common)
        n2 = sum(float(reg[n].double().pow(2).sum()) for n in common)
        start_desc += f" (|EMA - weights| / |weights| = {math.sqrt(d / n2):.4f})"
    start_desc = (f"the recipe's ({start_path})" if args.start == "recipe" else f"`{start_path}`") + f", {start_desc}"
    del reg, ema
    models = {}
    for name, spec in specs.items():
        path = local_path(spec)
        log.info("%s: %s", name, path)
        m_reg, m_ema = network(load(path))
        models[name] = m_ema or m_reg  # a .pt of EMA weights uses the "net." prefix
    rows, total = tensor_stats(start, models)
    if not rows:
        raise SystemExit("the models and the start checkpoint have no tensors in common")
    lines = report(rows, total, list(models), start_desc)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(args.out)


if __name__ == "__main__":
    main()
