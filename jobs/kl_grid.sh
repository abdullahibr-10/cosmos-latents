#!/bin/bash
# The KL-regularised fine-tuning grid on JUPITER: from the released action-conditioned weights, a control run with the
# normal loss only, and losses A, B and C at every alpha of ALPHAS, each held near the released model by the kl term
# (src/cosmos_latents/straighten.py), ITERS steps (8000) with a checkpoint every SAVE steps (2000). Every training job
# gets its own evaluation (steps SAVE*2 and ITERS, seeds 0,1,2) and angles job, and keeps those two checkpoints
# (KEEP_EVERY=SAVE*2); the planning test runs on the final checkpoints, four models per job (one per GPU), with the
# settings of the released model's velocity run. The kl term sits on the output for all three losses: the distance
# of a hidden state says nothing about the model (results/bridge/divergence.md: loss B moved block 8 by 1151 units
# and its output by 0.004, the collapsed alpha 0.3 moved block 8 by 36), so the output is the only place where a
# trust region means anything. Nothing already queued is touched; every job is new.
#   BETA    the kl weight, in the units of $RESULTS_DIR/bridge/divergence.md (jobs/jupiter_divergence.sbatch): the
#           output distance of the collapsed runs is 0.054 to 0.072, of the healthy alpha 0.2 run 0.032
#   ALPHAS              default "0.01 0.05 0.09 0.2 0.3 0.4 0.5"
#   LOSSES              default "A B C"; CONTROL=0 leaves the control run out
#   DRY=1               print the submissions, submit nothing
#   bash jobs/kl_grid.sh BETA=10
#   bash jobs/kl_grid.sh BETA=10 DRY=1
set -euo pipefail
for kv in "$@"; do export "$kv"; done
: "${BETA:?set BETA (the kl weight on the output, see divergence.md)}"
alphas="${ALPHAS:-0.01 0.05 0.09 0.2 0.3 0.4 0.5}"
losses="${LOSSES:-A B C}"
iters="${ITERS:-8000}"
save="${SAVE:-2000}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$here"
submit() {  # prints the job id, or a stand-in with DRY=1
  if [ "${DRY:-0}" = 1 ]; then echo "  sbatch $*" >&2; echo "DRY$RANDOM"; else bash jobs/submit.sh "$@"; fi
}
tag() { echo "$1" | tr -d . ; }  # 0.05 -> 005

# the runs: name, overrides
names=() extras=()
if [ "${CONTROL:-1}" = 1 ]; then
  names+=("kl_control")
  extras+=("model.config.straighten_lambda=0")
fi
for a in $alphas; do
  for l in $losses; do
    case "$l" in
      A) place="model.config.straighten_on=x0_hat model.config.straighten_loss=curvature" ;;
      B) place="model.config.straighten_on=hidden model.config.straighten_block=8 model.config.straighten_loss=curvature" ;;
      C) place="model.config.straighten_on=hidden model.config.straighten_block=8 model.config.straighten_loss=distance" ;;
      *) echo "LOSSES: A, B or C, not $l" >&2; exit 1 ;;
    esac
    names+=("kl_${l}_$(tag "$a")")
    extras+=("model.config.straighten_alpha=$a $place model.config.straighten_kl_on=output model.config.straighten_kl=$BETA model.config.straighten_teacher=\$START_PT")
  done
done
echo "${#names[@]} training runs of $iters steps from the released weights: ${names[*]}"

mid="$((save * 2))"
train_ids=() final=()
for i in "${!names[@]}"; do
  n="${names[$i]}"
  t="$(submit jobs/jupiter_train.sbatch "NAME=$n" START=released EXPERIMENT=ac_bridge_2b_straighten "ITERS=$iters" \
    "SAVE=$save" "KEEP_EVERY=$mid" "EXTRA=${extras[$i]}")"
  e="$(submit --dependency="afterok:$t" --kill-on-invalid-dep=yes jobs/jupiter_eval.sbatch \
    "EVALS=$n@$mid:0,1,2 $n@$iters:0,1,2")"
  g="$(submit --dependency="afterok:$t" --kill-on-invalid-dep=yes jobs/jupiter_angles.sbatch "ANGLES=$n@$mid $n@$iters")"
  echo "$n: train $t, eval $e, angles $g"
  train_ids+=("$t")
  final+=("$n@$iters")
done

# the planning test, four final checkpoints per job
for ((i = 0; i < ${#final[@]}; i += 4)); do
  plans="${final[*]:i:4}"
  deps="$(IFS=:; echo "${train_ids[*]:i:4}")"
  p="$(submit --dependency="afterok:$deps" --kill-on-invalid-dep=yes jobs/jupiter_plantest.sbatch \
    PLAN_DIR=plantest_velocity PROPOSAL=velocity COST=both SAMPLES=64 ROUNDS=3 "PLANS=$plans")"
  echo "planning test $p: $plans (after $deps)"
done
echo "done: ${#names[@]} training jobs, as many evaluation and angles jobs, $(( (${#final[@]} + 3) / 4 )) planning jobs"
