# cosmos-latents

How straight are the latent trajectories of [Cosmos-Predict2.5-2B](https://github.com/nvidia-cosmos/cosmos-predict2.5)?
Gradient-based planning in a learned latent space relies on Euclidean distance tracking progress towards a goal,
which holds when feasible trajectories are close to straight. This project measures the curvature of Cosmos latents
on robot videos at three points of the model, and compares them with the DINOv2 features used in
*Temporal Straightening for Latent Planning* on the same videos.

| stage | checkpoint | input | resolution, frames |
|---|---|---|---|
| encoder output (Exp 1) | Wan2.1 VAE of `2B/post-trained` | real Bridge clip | 256×320, up to 49 (13 latent) |
| base denoiser output (Exp 2) | `2B/post-trained` | frame 0 + the clip's instruction | 704×1280, 93 (24 latent) |
| action denoiser output (Exp 3) | `robot/action-cond` | frame 0 + the clip's robot actions | 256×320, 13 (4 latent) |

NVIDIA's repository is used unmodified at tag `v1.5.1`, through its own `Video2WorldInference` class.

## Metric

A video becomes a path $`z_0, \dots, z_{T-1}`$, one point per (latent) frame, flattened to a vector. Curvature is
the turn angle between consecutive steps $`v_t = z_{t+1} - z_t`$:

```math
\theta_t = \arccos \frac{\langle v_t, v_{t+1} \rangle}{\lVert v_t \rVert \, \lVert v_{t+1} \rVert}
```

0° is a straight path, 90° means consecutive steps are unrelated, above 90° the path partly turns back. A second
measure, ρ, is the Spearman correlation between latent distance and end-effector distance over all pairs of
latent frames.

## Results

100 Bridge clips (IRASim split), 35 sampling steps, guidance 3 for the base model and 0 for the action model.
Each denoiser output is compared with the encoder output of the same real clip at the denoiser's resolution and on the
same latent frames (Exp 2: 704×1280, the 4 to 20 latent frames the clip has; Exp 3: 256×320, 4 latent frames), so these
references differ from the 110.0° of Exp 1:

| latent | mean turn angle (all angles) | real clip → output, same frames (mean of clip means) | ρ |
|---|---|---|---|
| raw pixels, same frames (reference) | 107.3° | | 0.62 |
| encoder output | 110.0° | | 0.57 |
| base denoiser output | 104.8° | 105.9° → 104.5°: −1.4°, straighter in 61% of clips (Wilcoxon p = 0.0017) | 0.41 |
| action denoiser output | 106.9° | 107.9° → 106.9°: −1.0°, straighter in 91% of clips (p = 4.7e−16) | 0.73 |

None of the three latents moves along straight paths. The encoder output is about as curved as the raw pixels, and
the denoisers straighten their output only slightly. On the same videos, the Cosmos encoder output is about as curved
as the DINOv2 features the paper starts from (Bridge 110° vs 102°, PointMaze 109° vs 115°, at the same frame spacing):

![PCA comparison on Bridge](results/pca/pca_bridge.png)
![PCA comparison on PointMaze](results/pca/pca_maze.png)

The 100-clip tables are in [`results/report/tables.md`](results/report/tables.md), with a guide to each figure in
[`results/report/README.md`](results/report/README.md). The six-video numbers are in
[`results/pca/pca_numbers.csv`](results/pca/pca_numbers.csv), and those of the shared-PCA and distance-to-goal figures
([`pca_shared_bridge.png`](results/pca/pca_shared_bridge.png), [`pca_shared_maze.png`](results/pca/pca_shared_maze.png))
in [`results/pca/pca_shared_numbers.csv`](results/pca/pca_shared_numbers.csv). The executed notebook with every output
is [`results/pipeline.ipynb`](results/pipeline.ipynb).

## Layout

```
config.sh                 cluster paths and defaults, sourced by everything else
setup/                    workspace, environment, downloads; activate.sh is sourced by every job
jobs/                     Slurm jobs (A100); submit.sh adds account and log folder
src/cosmos_latents/
  cosmos.py               model loading, encoding, sampling, chained action rollouts, x0 recorder
  data.py                 Bridge and PointMaze loaders, video selection
  video.py                decoding, framing to the model resolution, pixel/latent frame bookkeeping
  metrics.py              turn angle, Spearman distance agreement
  dino.py                 DINOv2 CLS features with the paper's preprocessing
  pca.py, figures.py      2-D views and figure style
  comparison.py           trajectories of the PCA comparison
scripts/                  exp1_encoder, exp_denoiser (Exp 2/3), report, pca_paths, pca_figures
notebooks/pipeline.ipynb  the full pipeline on six videos, for presentation
tests/                    unit tests (CPU, no checkpoints needed)
results/                  figures and tables of the runs above
```

## Setup

Marvin (University of Bonn), from a login node:

```bash
bash setup/01_workspace.sh
bash setup/02_env.sh            # clones cosmos-predict2.5 v1.5.1, builds its cu128 environment with uv
(source setup/activate.sh && huggingface-cli login)   # accept the licenses of nvidia/Cosmos-Predict2.5-2B and
                                                      # the facebook/jepa-wms dataset first
bash setup/03_download.sh       # DiT checkpoints, Bridge, PointMaze
bash jobs/submit.sh jobs/smoke.sbatch
```

`setup/activate.sh` sets up the environment for interactive use and jobs. Inside a job it copies the environment,
NVIDIA's repo and this project to node-local disk first, since importing from Lustre stalls on small random reads.
It leaves the shell in NVIDIA's repository, which the inference code expects as its working directory.

## Running

One job brings everything up to date and runs the notebook on the results:

```bash
bash jobs/submit.sh jobs/run_all.sbatch
```

It computes only what is missing or was made with another guidance (Exp 1–3, the six PCA videos), rebuilds the
tables and figures, executes `notebooks/pipeline.ipynb`, and copies the figures, tables and executed notebook into
`results/`. The steps also run as separate jobs, for example to split Exp 2 from scratch over four GPUs:

```bash
bash jobs/submit.sh jobs/exp1_encoder.sbatch
for k in 0 1 2 3; do bash jobs/submit.sh jobs/exp2_base.sbatch "EXTRA=--shard $k/4"; done
bash jobs/submit.sh jobs/exp3_action.sbatch
bash jobs/submit.sh jobs/pca_paths.sbatch

source setup/activate.sh
python $PROJECT_DIR/scripts/report.py $RESULTS_DIR            # -> $RESULTS_DIR/report
python $PROJECT_DIR/scripts/pca_figures.py $RESULTS_DIR/pca    # -> $RESULTS_DIR/pca
```

The experiment scripts (`exp1_encoder.py`, `exp_denoiser.py`, `pca_paths.py`) skip outputs that already exist (for
the denoisers, with the same guidance), so a job can be resubmitted after a time-out.

Notebook: `bash jobs/submit.sh jobs/notebook.sbatch` starts JupyterLab on an A100 node; the job log prints the SSH
tunnel and the URL. The notebook reads the results above and replays in a few minutes once they are up to date.

Tests: `(source setup/activate.sh && cd "$PROJECT_DIR" && python -m pytest)`.

## Implementation notes

- **Denoiser estimates.** The checkpoints are rectified-flow models. `X0Recorder` wraps
  `get_velocity_fn_from_batch` and stores the clean-latent estimate $`x_0 = x_t - \sigma v`$, with
  $`\sigma`$ = timestep / 1000 the noise level, without modifying the repo. It records every model call for the action
  model and every 5th for the base model (`--record-every`).
- **Action rollouts.** `robot/action-cond` generates 13 frames per call. The PCA comparison chains four calls as
  `examples/action_conditioned.py` does, each starting from the last decoded frame of the previous call.
- **Guidance.** The action model is sampled with guidance 0, as in NVIDIA's benchmark of this checkpoint
  (`cosmos_predict2/_src/predict2/action/inference/inference.py`). With the public example's default of 7 the
  generated frames over-saturate within the first call. The base model uses 3.
- **Framing.** Bridge frames are resized and center-cropped exactly as the repo's `resize_input`. PointMaze frames are
  letterboxed, so the whole maze stays in view at 704×1280.
- **Environment.** The cu128 build (torch 2.7, cuDNN 9.7) from NVIDIA's Dockerfile. With the cu130 build (cuDNN 9.13)
  a Wan VAE convolution requests about 70 GiB of workspace at 704×1280.

## Limitations

- One sample per clip and 100 clips; Exp 3 sees 4 latent frames per clip, so 2 turn angles.
- Every clip is sampled with seed 0, so all clips of an experiment start from the same noise. The Wilcoxon p-values
  treat the clips as independent; a rerun with one seed per clip would show whether the small straightening holds.
- In the six-video comparison the encoder output is computed at 256×320 and the base denoiser works at 704×1280, so
  their turn angles are not directly comparable; the 100-clip comparison matches resolution and frames.
- Bridge clips are upscaled for the base model's 704×1280.
- PointMaze actions are mapped onto the arm's x-y translation for the action model, which was trained on Bridge only.
- On PointMaze only a small ball moves, so the first latent frame (frame 0 encoded alone) dominates the 2-D view of
  the encoder and base denoiser paths.
