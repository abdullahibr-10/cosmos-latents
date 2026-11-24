# cosmos-latents

How straight are the latent trajectories of [Cosmos-Predict2.5-2B](https://github.com/nvidia-cosmos/cosmos-predict2.5)?
Gradient-based planning in a learned latent space relies on Euclidean distance tracking progress towards a goal,
which holds when feasible trajectories are close to straight. This project measures the curvature of Cosmos latents
on robot videos at three points of the model in two ways: turn angles over 100 Bridge clips, and a PCA view of the paths
of six videos (Bridge and PointMaze), next to the DINOv2 features used in *Temporal Straightening for Latent Planning*.
A third part encodes clean trajectories of the Wall environment, the setting of that paper's Figure 1, with DINOv2.

| stage | checkpoint | input | resolution, frames |
|---|---|---|---|
| encoder output (Exp 1) | Wan2.1 VAE of `2B/post-trained` | real Bridge clip | 256×320, up to 49 (13 latent) |
| base denoiser output (Exp 2) | `2B/post-trained` | frame 0 + the clip's instruction | 704×1280, 93 (24 latent) |
| action denoiser output (Exp 3) | `robot/action-cond` | frame 0 + the clip's robot actions | 256×320, 13 (4 latent) |

NVIDIA's repository is used unmodified at tag `v1.5.1`, through its own `Video2WorldInference` class (on JUPITER at
`v1.5.2`, which has the same training and inference code and NVIDIA's CUDA 13 packages for ARM).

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

### Turn angles on 100 Bridge clips

100 Bridge clips (IRASim split), 35 sampling steps, guidance 3 for the base model and 0 for the action model.

Resolution and length change the turn angle by themselves, so each denoiser is compared with a reference made under
its own conditions: the same real clip, through the same encoder, at the denoiser's resolution, on the latent frames
that both the real clip and the generated video have.

- Exp 2 (base): 704×1280. The real clips have 4 to 20 latent frames and the generated video has 24, so the first 4 to
  20 are compared. Reference: 105.9°.
- Exp 3 (action): 256×320. The model makes 13 frames per call, so the first 4 latent frames are compared.
  Reference: 107.9°.

Exp 1's 110.0° (256×320, up to 13 latent frames) is a third setting, so compare each denoiser with its own reference,
not with the encoder row. The reference and the change are means over clips, so every clip counts once; the first
column pools all angles.

| latent | mean turn angle (all angles) | real clip → output, same frames (mean of clip means) | ρ |
|---|---|---|---|
| raw pixels, same frames (reference) | 107.3° | | 0.62 |
| encoder output | 110.0° | | 0.57 |
| base denoiser output | 104.8° | 105.9° → 104.5°: −1.4°, straighter in 61% of clips (Wilcoxon p = 0.0017) | 0.41 |
| action denoiser output | 106.9° | 107.9° → 106.9°: −1.0°, straighter in 91% of clips (p = 4.7e−16) | 0.73 |

None of the three latents moves along straight paths. The encoder output is about as curved as the raw pixels, and
the denoisers straighten their output only slightly.

### PCA view of six videos

To see the shape of the paths, six videos of 49 frames go through all four encoders: the 3 Bridge clips with the most
gripper travel among the 100 above, and 3 PointMaze episodes (DINO-WM data, every 2nd step) with the most ball travel.
DINOv2 ViT-S/14 gives one point per frame (CLS token). The Cosmos stages give one point per latent frame, 13 per
video; the action model is chained over four calls.

The videos are independent, so each path gets its own PCA and its own panel: one row per video, one column per
path. A panel shows the path on its first two principal components, with raw axes at equal scale; the path is not
moved, turned or scaled. The first column is the real gripper or ball position, to show how straight the motion itself
is. The axis labels give the share of the path's variance on PC1 and PC2.

The turn angle is computed in the full space: the picture shows the shape, the angle is the measurement. A 2-D view
can look smooth when the path is not straight: a random walk in many dimensions (turn angle 90°) looks like a smooth
arc on its own first two components. A zig-zag in the view goes with turn angles above 90°, where each step partly
undoes the step before.

| mean turn angle, 3 videos | Bridge | PointMaze |
|---|---|---|
| real motion, every frame | 38° | 26° |
| real motion, every 4th frame | 85° | 77° |
| DINOv2, every frame | 100° | 108° |
| DINOv2, every 4th frame | 102° | 115° |
| Cosmos encoder output | 110° | 109° |
| Cosmos base denoiser output | 104° | 91° |
| Cosmos action denoiser output | 108° | 108° |

The real motion is smooth from frame to frame (26° to 38°), but DINOv2 turns 100° to 108° on the same frames, also on
the rendered PointMaze scenes without camera noise. So the zig-zag of the DINOv2 paths comes from the features, not
from the motion. Cosmos has one latent frame per 4 video frames, so compare it with every 4th frame: there the motion
itself turns 77° to 85°, and the Cosmos encoder output is about as curved as DINOv2, more on Bridge and a little less
on PointMaze.

![PCA comparison on Bridge](results/bridge/pca/pca_bridge.png)
![PCA comparison on PointMaze](results/pointmaze/pca/pca_maze.png)

- **Bridge.** No path is straight. The encoder paths make large bends; the action denoiser follows the real arm, so its
  paths have similar shapes. The base denoiser draws a different arm and motion from frame 0 and the text, so its
  path belongs to another video of the same scene.
- **PointMaze.** Only a small ball moves. The first latent frame encodes frame 0 alone, so the first two steps dominate
  the 2-D view of the encoder and base paths (88% and 95% kept); the small later steps still turn back on average.
  The base denoiser's 91° does not mean a straighter path: its ball barely moves after the second step. The action
  model receives the ball motion as arm actions, which it was never trained on, and its ball stays near the start.

The 100-clip tables are in [`results/bridge/turn_angles/tables.md`](results/bridge/turn_angles/tables.md), with a
guide to each figure in [`results/bridge/turn_angles/README.md`](results/bridge/turn_angles/README.md). The six-video
numbers are in [`results/bridge/pca/pca_numbers.csv`](results/bridge/pca/pca_numbers.csv) and
[`results/pointmaze/pca/pca_numbers.csv`](results/pointmaze/pca/pca_numbers.csv). The executed notebook with every
output is [`results/pipeline.ipynb`](results/pipeline.ipynb).

### DINOv2 on clean Wall trajectories

The Wall environment of DINO-WM (`wall_single`: two rooms joined by a door) is the setting of Figure 1 of *Temporal
Straightening for Latent Planning*. DINOv2 ViT-S/14 (CLS token, the paper's preprocessing) encodes two sets of
trajectories:

- **Drawn.** The three trajectories of that figure: from the left room through the door to the right room, on
  straight lines at constant speed, 30 frames each. They are drawn with the Wall renderer of the paper's code. Drawn
  at the dot positions measured in dataset frames, this renderer reproduces the stored frames to 0.12 grey levels of
  255 (printed by the script).
- **Dataset.** Four clean stretches selected with `scripts/wall_select.py`: trajectory 1751 frames 0 to 18, 1443
  frames 0 to 18, 928 frames 0 to 18 and 984 frames 23 to 41. The dot's position is measured in every frame.

Each figure shows the trajectories in the arena and the DINOv2 vectors of their frames on the first two principal
components of these frames. All paths of a figure share this one view; nothing is moved, turned or scaled per path.

![DINOv2 on the drawn Wall trajectories](results/wall/pca/wall_pca_drawn.png)
![DINOv2 on the selected dataset stretches](results/wall/pca/wall_pca_dataset.png)

| mean over the paths | turn angle of the dot | DINOv2, 384-D | DINOv2, in the 2-D view | path variance in the view |
|---|---|---|---|---|
| drawn (3 paths) | 2° | 105° | 86° | 74% |
| dataset (4 paths) | 19° | 92° | 68° | 73% |

- The drawn dot moves on straight lines, but DINOv2 turns 105° per step on average: consecutive steps partly turn
  back. The curvature is in the features, not in the motion.
- The doorway frames make a large loop in the view, and the first and last frames of each path lie close together,
  although the dot crosses the whole arena.

The numbers of every path are in [`results/wall/pca/wall_pca_numbers.csv`](results/wall/pca/wall_pca_numbers.csv).

## Layout

```
config.sh                 cluster paths and defaults, sourced by everything else
setup/                    workspace, environment, downloads; activate.sh is sourced by every job
jobs/                     Slurm jobs (Marvin, A100; jupiter_* for JUPITER, GH200); submit.sh adds account and log
                          folder and accepts only the jobs of the cluster it runs on; collect_results.sh copies
                          the figures and tables from $RESULTS_DIR into results/
src/cosmos_latents/
  cosmos.py               model loading, encoding, sampling, chained action rollouts, x0 recorder
  data.py                 Bridge and PointMaze loaders, video selection
  video.py                decoding, framing to the model resolution, pixel/latent frame bookkeeping
  metrics.py              turn angle, Spearman distance agreement
  curvature.py            the paper's per-token curvature loss on a latent, and the one-step estimate x0_hat
  straighten.py           Bridge recipe plus a term on x0_hat or a block's tokens (curvature, or loss C's distance
                          alignment through a head inside the net) and the kl term to a frozen teacher
  planhead.py             planning readout on frozen latents: head, action-consistency and distance losses, metrics
  planner.py              sampling planner (cross-entropy method) over action sequences, costs, planning metrics
  train.py                NVIDIA's training script with CPU binding, resumable data order, our experiments
  dino.py                 DINOv2 CLS features with the paper's preprocessing
  pca.py, figures.py      2-D views and figure style
  comparison.py           trajectories of the PCA comparison
scripts/                  exp1_encoder, exp_denoiser (Exp 2/3, also our checkpoints), report, pca_paths,
                          pca_figures, wall_select and wall_pca (Wall environment), bridge_eval, bridge_metrics
                          and bridge_train_check (baseline), straighten_angles (angles per checkpoint),
                          plan_head (the planning readout, trained and evaluated), plan_head_local (is it
                          linear in the actions within one clip), plan_test (the offline planning test),
                          plan_batch_check (the batched imagination against NVIDIA's sampler, speed, fewer steps),
                          plan_diagnose (search or cost: why the planner stops short), model_divergence (how far
                          checkpoints are from the released model, in the kl term's units)
notebooks/pipeline.ipynb  the full pipeline on six videos, for presentation
tests/                    unit tests (CPU, no checkpoints needed)
results/                  figures and tables of the runs above, in the same folders as in $RESULTS_DIR
  bridge/turn_angles/     Exp 1-3: turn angles on 100 Bridge clips (tables.md, README.md, exp1-3, comparison)
  bridge/pca/             PCA view of the 3 Bridge clips
  bridge/baseline/        action-conditioned baseline: test episodes, scores of each checkpoint, training configs
  pointmaze/pca/          PCA view of the 3 PointMaze episodes
  wall/select/            the clean Wall stretches (wall_select)
  wall/pca/               DINOv2 on the Wall trajectories (wall_pca)
  wall/stages/            the Wall trajectories through DINOv2 and the three Cosmos stages
  pipeline.ipynb          the executed notebook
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

JUPITER (Juelich, nodes of 4 GH200 GPUs; project and budget `home`), from a login node, in a plain SSH terminal (a
login node ends the processes of a user who runs more than 20). Everything is written into our own folders:
`/e/scratch/home/abdullah` (code, results, checkpoints, caches) and `/e/fscratch/home/abdullah` (the environment). The
group's Bridge copy is only read, through a link. With this repository cloned to
`/e/scratch/home/abdullah/code/cosmos-latents`:

```bash
bash setup/jupiter_01_folders.sh    # folders, link to the group's Bridge copy, ~/.cache and ~/.local into scratch
bash setup/jupiter_02_env.sh        # uv, cosmos-predict2.5 v1.5.2, its CUDA 13 environment, FFmpeg 6 (about 45 min)
(source setup/activate.sh && hf auth login)   # accept the license of nvidia/Cosmos-Predict2.5-2B first
bash setup/jupiter_03_download.sh   # checkpoints and scoring networks: the compute nodes have no internet
bash jobs/submit.sh --reservation=develbooster jobs/jupiter_probe.sbatch   # checks on two test nodes, minutes
```

The jobs follow JSC's documentation: whole booster nodes (`--gres=gpu:4`, one task per node with all 288 CPUs, srun
given `--cpus-per-task`), and `CUDA_VISIBLE_DEVICES` listing the four GPUs before srun, since a task otherwise sees
one. Scratch deletes files not used for 90 days and fscratch for 30 days: the jobs renew the dates of our files once a
week, and `bash setup/jupiter_refresh.sh` does it after a break of three weeks or more.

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
python $PROJECT_DIR/scripts/report.py $RESULTS_DIR            # -> $RESULTS_DIR/bridge/turn_angles
python $PROJECT_DIR/scripts/pca_figures.py $RESULTS_DIR/pca    # -> $RESULTS_DIR/bridge/pca, pointmaze/pca
bash $PROJECT_DIR/jobs/collect_results.sh                     # figures and tables -> results/ of this repository
```

`$RESULTS_DIR` also keeps the model outputs these figures are made from (`exp1` to `exp3`, `pca` with the six videos,
`wall/stages/cosmos`); they are not copied.

The experiment scripts (`exp1_encoder.py`, `exp_denoiser.py`, `pca_paths.py`) skip outputs that already exist (for
the denoisers, with the same guidance), so a job can be resubmitted after a time-out.

Notebook: `bash jobs/submit.sh jobs/notebook.sbatch` starts JupyterLab on an A100 node; the job log prints the SSH
tunnel and the URL. The notebook reads the results above and replays in a few minutes once they are up to date.

Wall: the data is `wall/wall_single.zip` of the `facebook/jepa-wms` dataset on Hugging Face, unpacked into
`$DATA_DIR/wall_single`. Both scripts run on the CPU of a login node and write into `$RESULTS_DIR/wall/select` and
`$RESULTS_DIR/wall/pca`; the first `wall_select.py` run measures the dot in every frame of the dataset (10 to 20
minutes, cached):

```bash
source setup/activate.sh
python $PROJECT_DIR/scripts/wall_select.py --show 1751:0-18 1443:0-18 928:0-18 984:23-41   # selected stretches
python $PROJECT_DIR/scripts/wall_pca.py                                                    # the Wall figures
```

The Cosmos stages on the same trajectories run as one GPU job, `bash jobs/submit.sh jobs/wall_stages.sbatch`, which
writes into `$RESULTS_DIR/wall/stages`.

Bridge baseline: NVIDIA's `robot/action-cond` (and later our own training of it) rolled over a fixed list of Bridge
test episodes and scored with PSNR, SSIM, Latent L2 and FVD, following IRASim's evaluation code, the protocol of the
Cosmos-Predict2.5 report. The SDXL VAE and the I3D network are fetched once on a login node; the job rolls out and
scores one checkpoint (see `jobs/bridge_eval.sbatch` for its settings):

```bash
(source setup/activate.sh && python $PROJECT_DIR/scripts/bridge_metrics.py --download)
bash jobs/submit.sh jobs/bridge_eval.sbatch RUN=dryrun N=5        # 5 episodes, to check
bash jobs/submit.sh jobs/bridge_eval.sbatch "SEEDS=0 1 2"          # 100 episodes, 3 seeds
```

Our own training of the baseline runs NVIDIA's Bridge recipe (`ac_reason_embeddings_rectified_flow_2b_256_320`) on
the four A100 GPUs of one node, 8 clips per GPU and step. `setup/03_download.sh` fetches the checkpoint it starts
from. Before training, the job writes the batch arithmetic and every setting that differs from NVIDIA's released run
to `results/bridge/baseline/training/<NAME>.md`. A second submission continues from the newest checkpoint, with the
training data where the run stopped (NVIDIA's trainer alone would start the same data order again), so a run can also
be split over shorter jobs with the same GPUs. The evaluation job converts a training checkpoint and compares its
scores with those of the released model:

```bash
bash jobs/submit.sh --partition=sgpu_devel --time=01:00:00 jobs/bridge_train.sbatch NAME=smoke ITERS=200 SAVE=100 SAMPLE_EVERY=100
bash jobs/submit.sh jobs/bridge_train.sbatch                       # 16,000 steps, as the released model
bash jobs/submit.sh jobs/bridge_eval.sbatch TRAIN_RUN=2b_bridge_action_conditioned ITER=16000 "SEEDS=0 1 2"
```

The same 16,000 steps as three jobs of at most 8 hours on `sgpu_short`, each continuing the one before:

```bash
o="--job-name=cl-bridge-chain --partition=sgpu_short --time=08:00:00"
a=$(bash jobs/submit.sh $o jobs/bridge_train.sbatch NAME=2b_bridge_chain ITERS=6000)
b=$(bash jobs/submit.sh $o --dependency=afterany:$a jobs/bridge_train.sbatch NAME=2b_bridge_chain ITERS=12000)
c=$(bash jobs/submit.sh $o --dependency=afterany:$b jobs/bridge_train.sbatch NAME=2b_bridge_chain ITERS=16000)
```

With `--nodes=N` (at most 4 on Marvin), every node starts one torchrun and holds one FSDP shard group of its four
GPUs. Four nodes with `ACCUM=8` give 4 x 4 GPUs x 8 clips x 8 batches = 1,024 clips per step, our estimate of NVIDIA's
batch. Training stops 10 minutes (`STOP_BEFORE`) before the time limit of the job, so that the job ends normally; the
next job continues from the newest checkpoint. The same 16,000 steps as eight jobs of 2,000 steps on four nodes, where
Slurm cancels the later jobs if one of the first two jobs fails:

```bash
o="--nodes=4 --partition=sgpu_medium --time=1-00:00:00 --job-name=cl-bridge-1024 --kill-on-invalid-dep=yes"
t="jobs/bridge_train.sbatch NAME=2b_bridge_1024 ACCUM=8 SAVE=250 KEEP_EVERY=2000"
j=$(bash jobs/submit.sh $o $t ITERS=2000); g=$j
for s in 4000 6000 8000 10000 12000 14000 16000; do
  if [ $s -le 6000 ]; then d=afterok:$g; else d=afterany:$j,afterok:$g; fi
  j=$(bash jobs/submit.sh $o --dependency=$d $t ITERS=$s); [ $s != 4000 ] || g=$g:$j
done
```

Two checks of where a run differs from NVIDIA's released model. With `SPLIT=train` the evaluation takes 100 training
episodes instead of the test episodes, and compares with NVIDIA's model on the same episodes (`released_train`): a
model that scores much better on test episodes than on training episodes, compared with ours, has seen the test
episodes. `jobs/bridge_weights.sbatch` compares the weights of the runs with the recipe's start checkpoint. NVIDIA's
optimizer applies weight decay to every weight, and the cross-attention gets no gradient from the text embedding of
zeros, so these weights are a scaled copy of the start checkpoint, and the scale shows the sum of learning rate times
weight decay over the run (`results/bridge/baseline/weights.md`):

```bash
a=$(bash jobs/submit.sh jobs/bridge_eval.sbatch SPLIT=train)
bash jobs/submit.sh --dependency=afterok:$a jobs/bridge_eval.sbatch SPLIT=train TRAIN_RUN=2b_bridge_accum2 ITER=16000
bash jobs/submit.sh jobs/bridge_weights.sbatch "RUNS=2b_bridge_accum2:4000 2b_bridge_accum2 2b_bridge_chain"
```

On JUPITER, `jobs/jupiter_train.sbatch` is the same training on 8 nodes (32 GPUs) by default, with `BATCH` clips
per GPU, and `jobs/jupiter_eval.sbatch` runs four evaluations at a time on one node, one per GPU, each over all
episodes as on Marvin; `EVALS` lists them (see the job's header), also checkpoints outside our folders, which are only
read. First on the test nodes, then the runs:

```bash
bash jobs/submit.sh --reservation=develbooster --nodes=2 --time=01:00:00 jobs/jupiter_train.sbatch NAME=smoke ITERS=100 SAVE=50 SAMPLE_EVERY=50
bash jobs/submit.sh --reservation=develbooster --time=01:00:00 jobs/jupiter_eval.sbatch N=5 "EVALS=released:0 smoke@100:0"
bash jobs/submit.sh jobs/jupiter_train.sbatch NAME=2b_bridge_64_jupiter BATCH=2     # 32 GPUs x 2 clips = 64 per step
bash jobs/submit.sh jobs/jupiter_eval.sbatch "EVALS=released:0,1,2 2b_bridge_64_jupiter@16000:0"
```

Straightening (`src/cosmos_latents/straighten.py`): the experiment `ac_bridge_2b_straighten` is the recipe with the
curvature loss of *Temporal Straightening for Latent Planning* added on the denoiser's one-step prediction of the clean
latent, $`\hat{x}_0 = x_\sigma - \sigma \hat{v}`$, computed from the same forward pass as the main loss (no extra
network pass). The loss is the paper's per-token form: a path per 2 x 2 latent patch (the DiT's token grid), four
points, two turns, $`1 - \cos`$ of each turn, averaged, times `model.config.straighten_lambda` (0.01 by default, the
paper's). Frame 0 of $`\hat{x}_0`$ is the real conditioning frame. Every 100 steps rank 0 logs both loss terms, the
ratio of the gradients that the two losses send into $`\hat{v}`$, and the turn angles of $`\hat{x}_0`$ and of the real
latent (lines `N : straighten | ...`; the `loss` of wandb and of the `iter_speed` lines is the total, `edm_loss` the
main loss alone). With `model.config.straighten_on=hidden` the loss reads the tokens leaving block
`model.config.straighten_block` (default 8, counted from 1) instead, a path per token of 2048 values, through the net's
own `intermediate_feature_ids`: no loss says what these tokens should be, so the curvature loss trains blocks 1 to 8
without a target to fight, and the output is only changed through them. The checkpoints are evaluated like the
baseline's, at several steps to see the trend:

```bash
bash jobs/submit.sh --reservation=develbooster --nodes=2 --time=01:00:00 jobs/jupiter_train.sbatch NAME=smoke_straightA EXPERIMENT=ac_bridge_2b_straighten ITERS=100 SAVE=50 SAMPLE_EVERY=50 EXTRA="model.config.straighten_log_every=20"
bash jobs/submit.sh jobs/jupiter_train.sbatch NAME=2b_bridge_256_straightA EXPERIMENT=ac_bridge_2b_straighten ITERS=20000 EXTRA="model.config.straighten_lambda=0.01"
bash jobs/submit.sh jobs/jupiter_train.sbatch NAME=2b_bridge_256_straightB EXPERIMENT=ac_bridge_2b_straighten ITERS=20000 EXTRA="model.config.straighten_on=hidden model.config.straighten_block=8 model.config.straighten_lambda=0.01"
bash jobs/submit.sh jobs/jupiter_eval.sbatch "EVALS=2b_bridge_256_straightA@4000:0,1,2 2b_bridge_256_straightA@8000:0,1,2 2b_bridge_256_straightA@12000:0,1,2 2b_bridge_256_straightA@16000:0,1,2 2b_bridge_256_straightA@20000:0,1,2"
```

Weight ablation: `model.config.straighten_alpha` in (0, 1) weights the two terms as $`(1 - \alpha)\,L_{\text{main}} +
\alpha\,L_{\text{curv}}`$ instead of $`L_{\text{main}} + \lambda L_{\text{curv}}`$; the two are the same up to a factor on
the whole loss (which Adam does not see) with $`\lambda = \alpha / (1 - \alpha)`$, so the runs with $`\lambda`$ 0.01 and
0.1 stand for $`\alpha`$ 0.01 and 0.091. The log line then reads `main m x (1 - alpha) ... | curv c x alpha ...`. A
20k-step run needs one 12-hour job and a continuation with the same NAME (the job stops 10 minutes before its limit
and the continuation finishes the remaining steps, or ends at once when the run is complete):

```bash
for a in 0.05 0.2 0.3 0.4 0.5; do n="2b_bridge_256_alpha${a/./}"; t=$(bash jobs/submit.sh jobs/jupiter_train.sbatch NAME=$n EXPERIMENT=ac_bridge_2b_straighten ITERS=20000 EXTRA="model.config.straighten_alpha=$a"); bash jobs/submit.sh --dependency=afterany:$t jobs/jupiter_train.sbatch NAME=$n EXPERIMENT=ac_bridge_2b_straighten ITERS=20000 EXTRA="model.config.straighten_alpha=$a"; done
```

(A run reached 20,000 steps in one 9-hour job; the continuation then ends at once.)

The turn angles of the generated latents, the quantity the loss is about, come from Exp 3 run on our checkpoints:
`jobs/jupiter_angles.sbatch` runs `scripts/exp_denoiser.py --checkpoint` (frame 0 + the real actions of the same 100
training clips, 35 steps, guidance 0) for each checkpoint on one GPU, and `scripts/straighten_angles.py` writes
`$RESULTS_DIR/bridge/angles/table.md`: per run the mean turn angle per latent frame (Exp 3's number) and per 2 x 2
patch (what the loss trains), both against the real clip's encoder output, the curvature loss itself, and the angle
of the one-step estimate along the sampling chain; a second table has what a planner that follows latent distance
needs, rho (latent distance against end-effector distance over all frame pairs) and the share of steps along which
the distance to the clip's last frame falls, for the real and the generated latents.

```bash
bash jobs/submit.sh jobs/jupiter_angles.sbatch "ANGLES=released 2b_bridge_256_jupiter@20000 2b_bridge_256_straightA@4000 2b_bridge_256_straightA@12000 2b_bridge_256_straightA@20000"
```

Planning readout (`src/cosmos_latents/planhead.py`, `scripts/plan_head.py`): the post hoc form of an
action-consistency loss, on frozen latents, before any training with it. A small head (a linear layer per token, two
stride-2 convolutions over the 16 x 20 token grid, an MLP; 128 values per latent frame) is trained on the VAE latents
of 2,000 real training clips so that its step between two latent frames is linear in the four actions between them,
$`s_k - s_{k-1} \approx W A_k`$ with $`W`$ of unit-norm columns (so that the steps cannot shrink away; the gripper
state in the actions is replaced by its change, a state being no step), and so that its distances correlate with
end-effector distances (the correlation loss of SCALE). Nothing asks the path to be straight. `jobs/jupiter_planhead.sbatch`
encodes the clips (`exp1_encoder.py --no-frames`, one shard per GPU) and trains and evaluates the head on one GPU;
`$RESULTS_DIR/bridge/planhead/<TAG>/results.md` has, per set of clips and for three readouts (the end effector itself,
the raw latent with a least-squares $`W`$, the head), rho, the turn angle of the path, the share of steps along which
the goal distance falls, the action $`R^2`$, and the error of the total translation a planner with linear dynamics
reads off $`s_T - s_0`$. The sets are the training clips, held-out real clips, and the real and the generated clips
of the released model's Exp 3 and of each checkpoint's angles run: a generated clip that moved as its actions say
gives the same translation as its real clip. `--actions world` is a control with pose differences in the world frame
instead of NVIDIA's actions in the gripper's frame.

```bash
bash jobs/submit.sh --reservation=develbooster --time=00:30:00 jobs/jupiter_planhead.sbatch N_CLIPS=40 TAG=smoke "EXTRA=--epochs 3"
bash jobs/submit.sh jobs/jupiter_planhead.sbatch
bash jobs/submit.sh jobs/jupiter_planhead.sbatch TAG=world "EXTRA=--actions world"
```

The first run found no single $`W`$ across clips (action $`R^2`$ far below zero for the head, 0.84 for the end
effector itself with NVIDIA's gripper-frame actions), while the distance term held (rho 0.82 held out, 0.87 on the
4-frame clips, against 0.54 and 0.73 for the raw latent) and the generated clips of every checkpoint scored like the
real ones. `scripts/plan_head_local.py` then asks whether $`W`$ exists per clip: on the held-out clips with at least
8 steps, every step is predicted by a $`W`$ fitted on the clip's other steps (leave one step out), next to the global
fit where the clip is predicted by a $`W`$ fitted on all other clips, both with the four actions of a chunk summed
into one. A high per-clip $`R^2`$ next to a low global one means the action effect is fixed within a scene and
differs between scenes (Bridge has many camera placements), which a $`W`$ read from the first frame could serve.
`jobs/jupiter_planlocal.sbatch` runs it for the trained heads on the CPU of one node:

```bash
bash jobs/submit.sh jobs/jupiter_planlocal.sbatch          # -> $RESULTS_DIR/bridge/planhead/{vae,world}/local.md
```

On the real clips, the raw latent showed no linear action structure at all, the head's steps a weak global one
(least-squares $`R^2`$ 0.38 to 0.49, a better fit than the trained $`W`$ with its unit-norm columns reached), and
the per-clip fit, with 9 steps per clip, is too noisy to say more. The linear action model is not pursued further;
the distance part of the readout is.

Offline planning test (`src/cosmos_latents/planner.py`, `scripts/plan_test.py`): the question every loss is
finally judged by. On a Bridge test clip, frame 0 is the start and frame 12 the goal (one call of the model, 12
actions, 4 latent frames; over this horizon the real hand gets closer to the goal in 96% of the steps). A sampling
planner (cross-entropy method: 16 action sequences per round from a Gaussian per step and action dimension with the
training clips' standard deviation, the gripper held at its start state, the top quarter refit, 2 rounds, one noise
seed per clip) imagines each sequence with the model and takes as its cost the mean distance of the imagined latent
frames to the goal in the readout of `plan_head.py` (path cost). The demonstration's own actions and zero actions are
scored the same way. `summary.md` per model and `table.md` over models give the costs, the share of clips where the
planner's cost is at most the demonstration's, the progress towards the goal in the readout, the planned total
translation against the real one (cosine, length ratio) and the PSNR of the imagined end frame against the real one
under the planned, the real and zero actions; the PSNR under the real actions is the model's own faithfulness, the
ceiling. `jobs/jupiter_plantest.sbatch` runs one model per GPU (`PLANS` as `ANGLES` above), about 15 minutes per clip,
resumable:

```bash
bash jobs/submit.sh --time=00:40:00 jobs/jupiter_plantest.sbatch N_CLIPS=1 SAMPLES=2 ROUNDS=1 NUM_STEPS=5 "PLANS=released 2b_bridge_256_jupiter@20000"   # smoke
bash jobs/submit.sh jobs/jupiter_plantest.sbatch "PLANS=released 2b_bridge_256_jupiter@20000 2b_bridge_256_straightA@20000 2b_bridge_256_straightA01@20000"
```

First result (16 clips, 16 x 2 sequences, path cost): the demonstration's actions cost 0.27, standing still 0.53, the
planner's choice 0.36, on the released model and the baseline alike, so the cost separates good actions from bad
ones with nothing trained inside Cosmos; the search is the weak part (progress 0.39 against the demonstration's
0.83). Every straightened checkpoint up to α 0.2 plans like the baseline; α 0.3 and 0.4 collapsed between 16k and
20k steps and no longer follow the actions (progress 0.43 and 0.25 under the real actions). The stronger search has
two changes: `--proposal velocity` draws one velocity per sequence (`--segments` of them) plus small per-step noise,
the shape of Bridge demonstrations, instead of 12 independent steps, and `--cost both` adds the terminal distance to
the path cost, because the path cost alone rewards arriving early and makes the planner overshoot (on a toy world the
planned length is 1.27 times the demonstration's with the path cost and 1.03 with both):

```bash
bash jobs/submit.sh jobs/jupiter_plantest.sbatch PLAN_DIR=plantest_velocity PROPOSAL=velocity COST=both SAMPLES=64 ROUNDS=3 "PLANS=released 2b_bridge_256_jupiter@20000"
bash jobs/submit.sh jobs/jupiter_plantest.sbatch PLAN_DIR=plantest_steps64 PROPOSAL=steps COST=both SAMPLES=64 ROUNDS=3 "PLANS=released 2b_bridge_256_jupiter@20000"   # the same budget with independent steps
```

With 64 x 3 sequences the planner's progress rose from 0.37 to 0.60 with independent steps and to 0.68 with velocity
proposals (the demonstration: 0.83), its direction agreement to 0.86, and its sequences cost no more than the
demonstration's; but it overshoots, 1.5 times the demonstration's translation, and its imagined end frame stays
further from the real one (PSNR 19.5 against 24). `scripts/plan_diagnose.py` says whether that is the search or the
cost: per clip, whether the planner's best sequence costs more than the demonstration's actions (search short) or
costs no more while its end frame is further from the real one (cost fooled), and, along the real clips, whether the
readout's distance to a goal flattens once the hand has passed it. `jobs/jupiter_plandiag.sbatch` runs it on one node:

```bash
bash jobs/submit.sh jobs/jupiter_plandiag.sbatch "PLANS=velocity_released=$RESULTS_DIR/bridge/plantest_velocity/released velocity_baseline=$RESULTS_DIR/bridge/plantest_velocity/2b_bridge_256_jupiter_020000"   # -> $RESULTS_DIR/bridge/plantest_diagnose.md
```

The diagnostic found the search short in 81% to 100% of the clips and the cost fooled in 0% to 12%, and the readout's
distance does not flatten past the goal (slope after/before 0.99 and 1.01): the planner's optimiser, not the readout,
is what falls short of the demonstration.

### KL-regularised fine-tuning: the three losses held near the released model

The same three terms as objectives, with the released action-conditioned model as a frozen reference that the
trained copy is held near (`src/cosmos_latents/straighten.py`, the module docstring has the form): the student starts
from the released weights (`START=released` of `jobs/jupiter_train.sbatch`, which loads the consolidated .pt before
FSDP), the teacher is the same file (`model.config.straighten_teacher`), and `model.config.straighten_kl` = beta
weights the squared difference between the two models' outputs, divided by the teacher's mean square, on the velocity
(`straighten_kl_on=output`) for all three losses, since the divergence table below showed that the distance of a
hidden state says nothing about the model (loss B moved block 8 by 1151 units with the output 0.004 from the released
model, the same as the baseline; the collapsed alpha 0.3 moved block 8 by 36). Loss C inside the net is `straighten_loss=distance`: a `PlanHead` on the block's tokens,
`net.plan_head`, trained jointly, with the gripper positions integrated from the batch's own actions
(`planhead.integrate_actions`, NVIDIA's gripper-frame convention; distances within a clip do not depend on the
unknown start pose). The kl is 0 at step 1, which the log shows (`straighten_log_every`).

beta comes from `scripts/model_divergence.py`: on the same noised training clips, the relative velocity and block-8
differences of our checkpoints to the released model, with their main loss, and `main_ref / kl` per checkpoint, the
beta at which the kl term equals the main loss at that distance. `jobs/jupiter_divergence.sbatch` runs it on one GPU:

```bash
bash jobs/submit.sh jobs/jupiter_divergence.sbatch "MODELS=released 2b_bridge_256_jupiter@20000 2b_bridge_256_alpha02@20000 2b_bridge_256_straightB@20000 2b_bridge_256_alpha03@16000 2b_bridge_256_alpha03@20000 2b_bridge_256_alpha04@20000"   # -> $RESULTS_DIR/bridge/divergence.md
```

On 32 training clips at 4 noise levels, the output distance to the released model is 0.0037 for our baseline (two
healthy models), 0.032 for alpha 0.2 at 20k (healthy, 36° per patch), 0.039 for alpha 0.3 at 16k (just before its
collapse) and 0.054 and 0.072 for the collapsed alpha 0.3 and 0.4 at 20k; the main loss is 0.018 while the curvature
loss is of order 1, so a beta that matches the data term (`main_ref / kl`, 0.5) holds nothing, and matching the
straightening pull around the collapse distance gives beta about 10.

`jobs/kl_grid.sh` queues the grid, nothing else touched: a control run (the normal loss only), and A, B and C at
alpha 0.01, 0.05, 0.09, 0.2, 0.3, 0.4 and 0.5 in the convex form, 8,000 steps from the released weights, each with
its evaluation (steps 4,000 and 8,000, three seeds) and angles job, and the planning test of the final checkpoints
with the velocity run's settings, four models per job:

```bash
bash jobs/kl_grid.sh BETA=10 DRY=1   # the submissions, without submitting
bash jobs/kl_grid.sh BETA=10
```

The runs are read in three steps: did the trust region keep the model following its actions (the planning test's
progress and PSNR under the real actions, the quality scores against `kl_control`); did the term still move its
quantity (patch angle, block-8 angle, the head's rho); did anything reach the planner (rho and goal falls of the
generated clips, the planner's progress and length ratio against the released model's row).

Result of the 22 runs (8,000 steps each, `$RESULTS_DIR/bridge/baseline/kl_*`, `angles/table.md`,
`plantest_velocity/table.md`). Nothing collapsed: every run scores PSNR 25.6 to 26.0 and FVD 87 to 97 (released
26.32 and 81, `kl_control` 26.21 and 86), alpha 0.5 included, where alpha 0.3 and 0.4 without the trust region had
fallen to 20.6 and 19.3 dB; the distance to the teacher ended at 0.0026 to 0.011 for loss A (rising with alpha) and
0.0022 to 0.0028 for B and C, a fifth of the collapse distance. The trust region costs 0.5 dB at every alpha and
with every loss, also at alpha 0.01 where the term is 1% of the loss, so the cost is the kl term's (its gradient is
4 to 9 times the main loss's, the `kl/main` column of the log). Loss A straightens the generated paths to 95.1° at
alpha 0.5 (released 106.9°, token angle 108.7° to 79.0°, curvature 1.30 to 0.82), compressed from alpha 0.2 on
(100.9, 98.9, 96.5, 95.1°); that is the geometry of alpha 0.05 without the trust region (94.7°, 26.13 dB), 0.25 dB
lower. Straightness and quality are one knob: every degree is paid for, with or without the kl term. Loss B takes the
block-8 token angle to 3° and leaves the output where the control's is (106.6 to 107.0°). Loss C is satisfied from
the start (`dist` 0.001 to 0.014, a Pearson correlation of 0.99, also at alpha 0.01): the network is conditioned on
the actions, the positions the term aligns to are integrated from those actions, and the head reads them from tokens
that did not have to change, so the term constrains nothing about the video latent; output unchanged. The planning
table does not move: `planned beats real` 31% to 62% over all 24 rows, with the seven B runs, whose output equals
the control's, alone spanning 44% to 62% (16 clips, one clip is 6 points), no trend with alpha, progress planned
0.65 to 0.68 and length ratio 1.3 to 2.0 for every model, the released one included.

Planner check (no training): the planning test falls short of the demonstration with every model, so before it can
judge a latent space it has to be able to find what the demonstration finds. `--init demo` starts the search at the
demonstration's own parameters (its mean velocity per segment) with `--init-std` times the prior's spread, the start
itself scored first: with `--noise 0` the best sequence then costs at most what the demonstration's constant-velocity
version costs, and the run shows what the cost makes of the demonstration without the search having to find it. A
planner that stays there (length ratio near 1, progress near the demonstration's) has a cost that agrees with the
demonstration, and the shortfall is the search; one that leaves it for a lower cost with a longer path has a cost that
rewards overshooting. `--polish` scores the winner's velocities once more without their per-step noise (one
generation) and keeps that if it is better. Three jobs on the released model, the baseline, the control and the
straightest healthy run, each four models on one node:

```bash
bash jobs/submit.sh jobs/jupiter_plantest.sbatch PLAN_DIR=plantest_oracle PROPOSAL=velocity COST=both SAMPLES=64 ROUNDS=3 "EXTRA=--init demo --init-std 0.3 --noise 0" "PLANS=released 2b_bridge_256_jupiter@20000 kl_control@8000 kl_A_05@8000"   # what the cost makes of the demonstration
bash jobs/submit.sh --time=12:00:00 jobs/jupiter_plantest.sbatch PLAN_DIR=plantest_rounds5 PROPOSAL=velocity COST=both SAMPLES=64 ROUNDS=5 "EXTRA=--polish" "PLANS=released 2b_bridge_256_jupiter@20000 kl_control@8000 kl_A_05@8000"   # the same family, 5 rounds instead of 3
bash jobs/submit.sh jobs/jupiter_plantest.sbatch PLAN_DIR=plantest_seg3 PROPOSAL=velocity COST=both SEGMENTS=3 SAMPLES=64 ROUNDS=3 "EXTRA=--polish" "PLANS=released 2b_bridge_256_jupiter@20000 kl_control@8000 kl_A_05@8000"   # three velocities per sequence, the same budget
```

What the three gave (16 clips, the four models within noise of each other in every one). Started at the
demonstration, the planner left it: plans 1.20 to 1.27 times the demonstration's length, path cost 0.21 against its
0.23, progress 0.74 to 0.76 against 0.80 to 0.83, PSNR 21 against 24; the cost prefers a plan that passes the goal
early to one that ends on it. Five rounds raised progress to 0.70 to 0.72 (from 0.65 to 0.68) and the overshoot to
1.5 to 1.9 (from 1.3 to 1.6): a stronger search exploits the path half of the cost harder. Three velocities per
sequence at the same budget: 0.65 to 0.70, no better. So the path half of the cost is what misleads, and the budget
was never what the papers plan with.

Planner under DINO-WM's conditions. DINO-WM (arXiv 2411.04983) plans with the cross-entropy method on the squared
distance between the final predicted latent and the goal latent, nothing along the path, with 100 samples x 10
iterations in its timing experiment (1,000 rollouts per plan, 53 s with a predictor that takes 0.014 s per batch of
32), open-loop plans evaluated next to replanning ones. A Cosmos rollout took 6 seconds, so the planner here ran at
192 rollouts, a fifth of that, with a cost that half rewards speed. `cosmos.imagine_batch` makes the rollouts cheap
enough: B action sequences in one sampling run (NVIDIA's scheduler, timesteps and seed, step for step; the same noise
for every sequence; the start frame encoded once; at guidance 0 the conditional pass only, where NVIDIA's sampler
also runs the unconditional pass and multiplies it by 0), `--batch B` of `plan_test.py`, and `--num-steps 10`
instead of 35. `scripts/plan_batch_check.py` (`jobs/jupiter_batchcheck.sbatch`, minutes on the develbooster
reservation) checks it before anything runs on it: the latents of the two samplers on one clip, the seconds per
sequence at every batch size and step count, and the PSNR under the real actions at 10 steps:

```bash
bash jobs/submit.sh --reservation=develbooster jobs/jupiter_batchcheck.sbatch   # -> $RESULTS_DIR/bridge/plan_batch_check.md
bash jobs/submit.sh jobs/jupiter_plantest.sbatch PLAN_DIR=plantest_end1000 PROPOSAL=velocity COST=end SAMPLES=100 ROUNDS=10 BATCH=16 NUM_STEPS=10 "EXTRA=--polish" "PLANS=released 2b_bridge_256_jupiter@20000 kl_control@8000 kl_A_05@8000"   # DINO-WM's objective and budget
```

The pass is the released model's row: progress near the demonstration's 0.8 and length ratio near 1. The other
three rows are then the model comparison under a planner that plans.

With 1,000 rollouts and the end cost, every model reaches progress 0.76 (the demonstration 0.83) with plans 1.5 to
1.8 times too long and end frames at 20 dB: different moves reach the same readout distance. `scripts/plan_axes.py`
(`jobs/jupiter_planaxes.sbatch`) says which motions the cost sees: per axis of the gripper's motion, the R2 of a ridge
fit from the change of the latent and of the readout, and how strongly their squared distances grow along it (a
non-negative fit over all frame pairs, the largest 1). The readout's distance grows with y (1.00), x at half that
(0.49), z at a fifth (0.19), and hardly with rotation and gripper (0.01 to 0.09), while the latent's distance grows
with x (0.88), z (0.37), roll (0.26) and gripper (0.34) as well; rotation is weak in the latent itself (R2 0.04 to
0.15). The readout learns this from its target: distances in metres of x, y, z, where y moves most. `--target pose`
of `plan_head.py` makes the distance alignment match the 7-axis pose (x, y, z, roll, pitch, yaw unwrapped along the
clip, gripper), each axis divided by its spread over the training clips, so that a typical motion along any axis
counts the same (the spreads are kept in `head.pt`). The readout, the check and the planner on it, one after another:

```bash
p=$(bash jobs/submit.sh jobs/jupiter_planhead.sbatch TAG=pose "EXTRA=--target pose") && bash jobs/submit.sh --dependency=afterok:$p --kill-on-invalid-dep=yes jobs/jupiter_planaxes.sbatch TAG=pose && bash jobs/submit.sh --dependency=afterok:$p --kill-on-invalid-dep=yes jobs/jupiter_plantest.sbatch HEAD=$RESULTS_DIR/bridge/planhead/pose PLAN_DIR=plantest_end1000_pose PROPOSAL=velocity COST=end SAMPLES=100 ROUNDS=10 BATCH=16 NUM_STEPS=10 "EXTRA=--polish" "PLANS=released 2b_bridge_256_jupiter@20000 kl_control@8000 kl_A_05@8000"
```

With the pose readout the readout sees x, y and z alike (distance weights 0.84, 1.00, 0.90; rotation 0.19 to 0.23,
weak in the latent itself), and the plans grew to 1.8 to 1.9 times the demonstration's length: the readout was not
what the planner exploited.

Planning in the DiT's own feature space (`scripts/plan_hidden.py`, `jobs/jupiter_planhidden.sbatch`). In the papers
that shape a latent for planning (temporal straightening, arXiv 2603.12231; Temporal-Distance JEPA, 2607.25337;
value-guided JEPA, 2601.00844), the shaped space is the space the planner measures in, and the encoder is free to
change it. Cosmos's latent space is fixed by its frozen VAE, so a loss on the DiT's output can only make it predict
other paths, which is what loss A paid for in quality; the DiT's own features (block 8) are a space the losses can
change for free (loss B straightened them to 3 degrees per token with the output unchanged). The planner here
measures in that space: `cosmos.block_features` reads the tokens leaving block 8 for a clean latent noised to 0.3,
with every action zero and the start frame as the conditioning frame, so that commanded actions cannot enter the
features; the goal is the last latent frame of a clip of the start frame and then the goal frame held still. The
cost is the RMS distance of the last imagined frame's features to the goal's, plus a penalty on moves beyond 2 std
of the training moves (`planner.ood_penalty`, the guard of PLDM, 2502.14819). Two planners: CEM (100 x 10, velocity
proposals) and gradient descent through the imagination (`planner.gd_plan`, `cosmos.imagine_batch(grad=True)`, each
net call recomputed in the backward pass), the planner the straightening paper reports its gains with. Every plan is
judged in the pose readout and by its end frame's PSNR, the same for every model. First a check along the real clips
in each model's features (turn angle, share of steps along which the distance to the goal falls, agreement with the
gripper's distance to its goal). The comparison: the baseline against straightB (the same recipe plus loss B), and
kl_control against kl_B_05. Prediction, from the straightening paper: the straightened features plan better under
gradient descent and little better under CEM. A smoke on the develbooster reservation first, the full run after it:

```bash
s=$(bash jobs/submit.sh --reservation=develbooster --time=00:45:00 jobs/jupiter_planhidden.sbatch N_CLIPS=1 PLAN_DIR=plan_hidden_smoke "EXTRA=--samples 16 --rounds 2 --gd-inits 2 --gd-iters 3" "PLANS=2b_bridge_256_jupiter@20000 2b_bridge_256_straightB@20000") && bash jobs/submit.sh --dependency=afterok:$s --kill-on-invalid-dep=yes jobs/jupiter_planhidden.sbatch "PLANS=2b_bridge_256_jupiter@20000 2b_bridge_256_straightB@20000 kl_control@8000 kl_B_05@8000"
```

Result (64 clips; `scripts/plan_compare.py` gives the paired differences with bootstrap intervals): in the
straightened block features (straightB: 4.4 degrees per token, the distance to the goal falling at every step,
rho 0.86, against 119 degrees, 95% and 0.78 for the baseline) CEM gets 0.21 of the way instead of 0.09
([+0.08, +0.17], better in 72% of clips) and moves the right way (cosine 0.41 against -0.15), and kl_B_05 0.33
instead of kl_control's 0.10 ([+0.16, +0.30], 84% of clips); gradient descent gains direction but not progress.
kl_A_05 (the straightened output) plans no better and its block features are worse (61%, rho 0.47). In every
model the planner finds moves that score better than the real moves in 83 to 97% of clips while getting a third
of the way: the raw feature distance is easy to fool.

The temporal-distance cost (`src/cosmos_latents/tdcost.py`, after Temporal-Distance JEPA, arXiv 2607.25337): a
head on each model's pooled block features (2 x 2 cells, 80 tokens) with a directed distance (MRN), trained on
2,000 real clips so that the distance from the features of latent frame t to the goal at latent frame k equals k - t,
with a hinge that keeps other clips' goals at least 4 away. The goals are embedded as the planner embeds them (start
frame, then the goal frame held). `scripts/td_features.py` and `scripts/td_head.py` (`jobs/jupiter_td.sbatch`),
then the planning test with that distance as the cost (`--td-head`, `TD_DIR`):

```bash
t=$(bash jobs/submit.sh jobs/jupiter_td.sbatch "PLANS=2b_bridge_256_jupiter@20000 2b_bridge_256_straightB@20000 kl_control@8000 kl_B_05@8000") && bash jobs/submit.sh --dependency=afterok:$t --kill-on-invalid-dep=yes jobs/jupiter_planhidden.sbatch PLAN_DIR=plan_td TD_DIR=$RESULTS_DIR/bridge/td "PLANS=2b_bridge_256_jupiter@20000 2b_bridge_256_straightB@20000 kl_control@8000 kl_B_05@8000"
```

Firming up result 3 and the data-size ablation. The earlier run (`plan_td`) used 64 clips and one planner seed.
`--plan-seed` changes only the planners' randomness (the noise of the imagination and of the feature pass stays
that of `--seed`, as in the judges' training); `--clip-seed` draws other test clips (64 new clips overlap the first
64 in about one clip). `scripts/plan_compare.py` takes several runs per side (`A,B=C,D`) and averages them per clip,
so the seeds are pooled and the clip sets joined. The data-size ablation trains the judges on 100, 300 and 1,000 of
the 1,800 training clips (`td_head.py --n-train`, the same held-out clips and number of updates) from the features
already embedded (`FEATURES_FROM=td`), then plans with the 100- and 300-clip judges. Does straightening let the judge
learn from fewer clips?

```bash
P="PLANS=2b_bridge_256_jupiter@20000 2b_bridge_256_straightB@20000 kl_control@8000 kl_B_05@8000"
bash jobs/submit.sh jobs/jupiter_planhidden.sbatch PLAN_DIR=plan_td_s1 TD_DIR=td "EXTRA=--plan-seed 1" "$P"
bash jobs/submit.sh jobs/jupiter_planhidden.sbatch PLAN_DIR=plan_td_c1 TD_DIR=td "EXTRA=--clip-seed 1" "$P"
for n in 100 300 1000; do bash jobs/submit.sh --time=01:00:00 jobs/jupiter_td.sbatch TD_NAME=td_n$n FEATURES_FROM=td "EXTRA=--n-train $n" "$P"; done
```

Other planning costs (`plan_hidden.py --cost`): `block_std` standardises each channel of the block features on the
start and goal frames before the RMS (does a straightened layer plan better only because a few channels grew?),
`vae` compares the last latent frame and `pixel` the decoded last frame with the goal (the sampling planner only).
Each in its own `PLAN_DIR`, for example `PLAN_DIR=plan_cost_vae "EXTRA=--cost vae"`.

The kl runs for 20,000 steps (the 8,000-step grid was compared with runs of 20,000 steps without kl, which is not a
matched comparison). `jobs/kl_grid.sh` takes `SUFFIX` (new run names), `SEGMENTS` (training jobs that continue one
another; a job has 12 hours), `MID` (the middle evaluation) and `PLAN=hidden` (planning with the plain block distance,
the pixel distance and the learned judge, after the trainings):

```bash
bash jobs/kl_grid.sh BETA=10 ITERS=20000 SAVE=1000 SEGMENTS=4 MID=8000 SUFFIX=_20k LOSSES=A "ALPHAS=0.2 0.5" PLAN=hidden
```

Tests: `(source setup/activate.sh && cd "$PROJECT_DIR" && python -m pytest)`; `tests/test_straighten.py` composes the
experiment with NVIDIA's config code and runs only with `CL_NVIDIA_TESTS=1` in that environment.

## Implementation notes

- **Denoiser estimates.** The checkpoints are rectified-flow models. `X0Recorder` wraps
  `get_velocity_fn_from_batch` and stores the clean-latent estimate $`x_0 = x_t - \sigma v`$, with
  $`\sigma`$ = timestep / 1000 the noise level, without modifying the repo. It records every model call for the action
  model and every 5th for the base model (`--record-every`).
- **Straightening loss.** `StraightenedActionModel` calls NVIDIA's `training_step` unchanged and adds
  $`\lambda \, \mathcal{L}_{\text{curv}}`$ of $`\hat{x}_0`$, or of a block's tokens, to the loss it returns; NVIDIA's
  code is not modified (for the hidden state the model's `denoise` is repeated with the net asked for the block's
  output, which NVIDIA's net returns after any activation checkpointing of the block, so the loss can train it). The
  experiment is a copy of the recipe's config with the model group swapped, so the recipe's settings (learning rate,
  start checkpoint, conditioning, data) are the same by construction (`tests/test_straighten.py` checks this). A pair
  of steps counts in the loss when both are longer than $`10^{-6}`$, as in the paper's code; on Bridge most 2 x 2
  patches are static background, and they dominate the mean.
- **Action rollouts.** `robot/action-cond` generates 13 frames per call. The PCA comparison chains four calls as
  `examples/action_conditioned.py` does, each starting from the last decoded frame of the previous call.
- **Guidance.** The action model is sampled with guidance 0, as in NVIDIA's benchmark of this checkpoint
  (`cosmos_predict2/_src/predict2/action/inference/inference.py`). With the public example's default of 7 the
  generated frames over-saturate within the first call. The base model uses 3.
- **Framing.** Bridge frames are resized and center-cropped exactly as the repo's `resize_input`. PointMaze frames are
  letterboxed, so the whole maze stays in view at 704×1280.
- **Training launch.** NVIDIA's distributed setup binds each process to the CPUs next to its GPU and opens
  `libcudart.so` by its unversioned name. A Marvin job holds only some CPUs of a node, and the nodes have no system
  CUDA. So `cosmos_latents.train` keeps the binding within the CPUs of the job, and `setup/activate.sh` links
  `libcudart.so` to the copy in the pip wheel. The training itself is NVIDIA's code, unchanged.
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
- Bridge training: NVIDIA does not give the number of GPUs of its released run, so its batch per optimizer step is
  unknown. Our run uses 4 GPUs x 8 clips = 32 clips per step; `ACCUM` accumulates more batches per step.
- On PointMaze only a small ball moves, so the first latent frame (frame 0 encoded alone) dominates the 2-D view of
  the encoder and base denoiser paths.
- Wall: the figures above come from the first DINOv2 run (CLS token, 224 px). The later runs (CLS and patch tokens at
  196 px, and the Cosmos stages in `results/wall/stages`) are not described here yet. Each Wall figure has its own
  PCA, fit on its own frames, so the axes of two figures cannot be compared.
