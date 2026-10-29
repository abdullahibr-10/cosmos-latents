"""Checks of the JUPITER environment: setup/jupiter_02_env.sh runs it on a login node, jobs/jupiter_probe.sbatch with
--gpu on the GPU nodes.

Prints the versions of the packages the jobs depend on. Then it decodes one Bridge test video with decord, which
NVIDIA's Bridge training reads the videos with, and with the ffmpeg program, which mediapy runs for the evaluation, and
prints both frame counts and how much their first frames differ (a little, from the conversion to RGB, is normal). With
--gpu also a bfloat16 matmul, torch.compile, and libcudart.so opened by this plain name, as NVIDIA's distributed setup
does.
"""

import argparse
import ctypes
import glob
import json
import os
import sys


def first_test_video(data_dir: str) -> str:
    files = glob.glob(os.path.join(data_dir, "bridge", "annotation", "test", "*.json"))
    stem = lambda f: os.path.basename(f)[:-5]  # noqa: E731
    first = min(files, key=lambda f: (0, int(stem(f))) if stem(f).isdigit() else (1, 0))
    with open(first) as fh:
        video = json.load(fh)["videos"][0]
    return os.path.join(data_dir, "bridge", video["video_path"] if isinstance(video, dict) else video)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", action="store_true", help="also check the GPU (in a job)")
    args = ap.parse_args()

    import cosmos_predict2  # noqa: F401
    import decord
    import flash_attn
    import mediapy
    import natten
    import numpy as np
    import torch
    import transformer_engine

    import cosmos_latents  # noqa: F401

    print(
        f"python {sys.version.split()[0]}, torch {torch.__version__}, CUDA {torch.version.cuda}, "
        f"cuDNN {torch.backends.cudnn.version()}, NCCL {'.'.join(map(str, torch.cuda.nccl.version()))}"
    )
    print(
        f"transformer_engine {transformer_engine.__version__}, flash_attn {flash_attn.__version__}, "
        f"natten {natten.__version__}, decord {decord.__version__}"
    )

    path = first_test_video(os.environ["DATA_DIR"])
    reader = decord.VideoReader(path, ctx=decord.cpu(0))
    a = reader[0].asnumpy()
    b = np.asarray(mediapy.read_video(path))
    diff = np.abs(a.astype(np.int16) - b[0].astype(np.int16))
    print(
        f"{path}: decord {len(reader)} frames of {a.shape}, ffmpeg {len(b)} frames of {b.shape[1:]}; the first frames "
        f"differ by {diff.mean():.2f} on average and by {diff.max()} at most (of 255)"
    )

    if args.gpu:
        x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
        assert torch.isfinite(x @ x).all()
        f = torch.compile(lambda t: torch.sin(t) * 2)
        assert torch.allclose(f(x.float()), torch.sin(x.float()) * 2)
        ctypes.CDLL("libcudart.so")
        print("bfloat16 matmul, torch.compile and libcudart.so: ok")


if __name__ == "__main__":
    main()
