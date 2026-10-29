#!/bin/bash
# JUPITER, setup step 1 (login node, seconds): our folders in scratch ($WS) and fscratch ($FAST), the link to the
# group's Bridge copy (only read), and ~/.cache and ~/.local as links into scratch, since the home folder holds only
# 20 GB and 80,000 files. Nothing is written outside these folders and the home folder.
#   bash setup/jupiter_01_folders.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export CL_SYSTEM=jupiter
source config.sh
[ -d /e/scratch/home ] && [ -d /e/fscratch/home ] || { echo "no /e/scratch/home or /e/fscratch/home: is this JUPITER?" >&2; exit 1; }
for d in "$WS" "$FAST"; do
  if [ -e "$d" ] && [ ! -O "$d" ]; then
    echo "$d belongs to $(stat -c %U "$d"); give another folder name: CL_USER_DIR=<name> in config.sh" >&2
    exit 1
  fi
done

mkdir -p "$WS"/{bin,code,data,logs,tmp,checkpoints,imaginaire-output,results/bridge/baseline} \
  "$WS"/cache/{hf,torch,xdg,matplotlib,wandb} "$FAST"/{envs,python,cache/uv,cache/triton,cache/nv}
chmod 700 "$HF_HOME"  # for the Hugging Face token: scratch is readable for the group

# Bridge: the group's copy, if it has the IRASim split as on Marvin.
want="train 25460 val 1737 test 1738"
got="$(for s in train val test; do printf '%s %s ' "$s" "$(ls "$BRIDGE_SOURCE/annotation/$s" 2>/dev/null | wc -l)"; done)"
if [ "${got% }" != "$want" ]; then
  echo "Bridge at $BRIDGE_SOURCE has episodes $got; expected $want" >&2
  exit 1
fi
if [ -e "$DATA_DIR/bridge" ] && [ ! -L "$DATA_DIR/bridge" ]; then
  echo "$DATA_DIR/bridge exists and is not a link; move it away first" >&2
  exit 1
fi
ln -sfn "$BRIDGE_SOURCE" "$DATA_DIR/bridge"
echo "Bridge: $DATA_DIR/bridge -> $BRIDGE_SOURCE ($got)"

# ~/.cache and ~/.local: links into scratch, unless they hold files already. Only we can read them, as in the home
# folder (tokens and keys end up there); the README keeps them from being deleted as empty folders.
mkdir -p "$WS/home"
chmod 700 "$WS/home"
for d in .cache .local; do
  link="$HOME/$d" target="$WS/home/${d#.}"
  if [ -L "$link" ]; then
    echo "~/$d -> $(readlink "$link")"
  elif [ -e "$link" ] && [ -n "$(ls -A "$link")" ]; then
    echo "~/$d holds files, so it stays in the home folder"
  else
    [ ! -e "$link" ] || rmdir "$link"
    mkdir -p "$target"
    echo "The home folder's $d (link ~/$d), made by setup/jupiter_01_folders.sh." >"$target/README"
    ln -s "$target" "$link"
    echo "~/$d -> $target"
  fi
done
echo "folders: $WS and $FAST"
