"""Check a Bridge training run before it starts (jobs/bridge_train.sbatch).

Reads the config that NVIDIA's trainer resolves for the run (`python -m scripts.train --dryrun` writes it as
config.yaml, with every value as a string) and, if given, the config of NVIDIA's released Bridge run. Writes the batch
arithmetic and every setting that differs between the two to a Markdown file, and prints the same. Then it fetches the
checkpoint that the run starts from, so that the GPU processes do not all download it at the same time.
    python scripts/bridge_train_check.py OURS.yaml --released RELEASED.yaml --gpus 4 --out config_diff.md
"""

import argparse
import json
import os

import yaml

RELEASED_STEP = 16_000  # robot/action-cond is iter_000016000 of its run (cosmos_oss/checkpoints_predict2.py)
MISSING = object()


def flatten(node, prefix=""):
    """Nested dicts and lists as one {dotted.key: value} dict."""
    if isinstance(node, dict) and node:
        items = node.items()
    elif isinstance(node, list) and node:
        items = enumerate(node)
    else:
        return {prefix: node}
    out = {}
    for key, value in items:
        out.update(flatten(value, f"{prefix}.{key}" if prefix else str(key)))
    return out


def differences(released, ours):
    """[(setting, released value, our value)] for every setting whose value differs, MISSING where one has none."""
    a, b = flatten(released), flatten(ours)
    rows = [(key, a.get(key, MISSING), b.get(key, MISSING)) for key in sorted(a.keys() | b.keys())]
    return [row for row in rows if row[1] != row[2]]


def cell(value):
    text = "not set" if value is MISSING else value if isinstance(value, str) else json.dumps(value)
    return "`" + text.replace("|", "\\|").replace("`", "'") + "`"


def integer(value):
    return int(float(value))  # config.yaml stores numbers as strings


def arithmetic(cfg, gpus):
    batch = integer(cfg["dataloader_train"]["batch_size"])
    accum = integer(cfg["trainer"].get("grad_accum_iter", 1))
    ranks = gpus // integer(cfg.get("model_parallel", {}).get("context_parallel_size", 1))
    batches = f" x {accum} accumulated batches" if accum > 1 else ""
    return (
        f"{ranks} GPUs x {batch} clips{batches} = {ranks * batch * accum} clips per optimizer step, "
        f"{cfg['trainer']['max_iter']} steps, learning rate {cfg['optimizer']['lr']}."
    )


def fetch(load_path):
    """Local path and size in bytes of the checkpoint at load_path, downloaded first if it is not in the cache."""
    import cosmos_predict2.config  # noqa: F401  (registers NVIDIA's checkpoints)
    from cosmos_predict2._src.imaginaire.utils.checkpoint_db import download_checkpoint

    path = download_checkpoint(load_path)
    if os.path.isfile(path):
        return path, os.path.getsize(path)
    return path, sum(os.path.getsize(os.path.join(d, f)) for d, _, files in os.walk(path) for f in files)


def report(ours, released, gpus):
    lines = [f"# Training run `{ours['job']['name']}`", "", arithmetic(ours, gpus)]
    lines.append(f"Start checkpoint: `{ours['checkpoint']['load_path']}`.")
    lines.append("")
    if released is None:
        lines.append("The config of NVIDIA's released run did not resolve, so there is no comparison.")
        return lines
    rows = differences(released, ours)
    lines += [
        f"NVIDIA's released model is step {RELEASED_STEP} of the run `{released['job']['name']}`. NVIDIA does not give "
        "the number of GPUs of that run. "
        f"{len(rows)} settings of the resolved configs differ:",
        "",
        "| setting | NVIDIA's released run | this run |",
        "|---|---|---|",
    ]
    lines += [f"| `{key}` | {cell(a)} | {cell(b)} |" for key, a, b in rows]
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="config.yaml of the run")
    ap.add_argument("--released", help="config.yaml of NVIDIA's released run")
    ap.add_argument("--gpus", type=int, required=True, help="GPUs of the run")
    ap.add_argument("--out", required=True, help="Markdown file to write")
    ap.add_argument("--no-fetch", action="store_true", help="do not fetch the start checkpoint")
    args = ap.parse_args()

    with open(args.config) as f:
        ours = yaml.safe_load(f)
    released = None
    if args.released:
        with open(args.released) as f:
            released = yaml.safe_load(f)
    lines = report(ours, released, args.gpus)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(args.out)

    if not args.no_fetch and ours["checkpoint"]["load_path"]:
        path, size = fetch(ours["checkpoint"]["load_path"])
        print(f"start checkpoint at {path}, {size / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
