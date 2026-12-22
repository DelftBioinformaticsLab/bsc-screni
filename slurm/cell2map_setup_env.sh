#!/bin/bash
#SBATCH --job-name=c2m-setup
#SBATCH --output=output/cell2map/logs/%x_%j.out
#SBATCH --account=daic-eemcs-insy-prb
#SBATCH --partition=daic-eemcs-insy-prb,all
#SBATCH --qos=normal
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1

# Solve and install the `cell2map` pixi environment into $REPO/.pixi, then
# check that torch sees the GPU and that Cell2Map and Tangram import.
# Run once (and again after pixi.toml changes): sbatch slurm/cell2map_setup_env.sh
REPO="${REPO:-$SLURM_SUBMIT_DIR}"
SIF="${SIF:-/tudelft.net/staff-umbrella/ScReNI/bsc-screni/container_0-1-3.sif}"
PIXI_ROOT="${PIXI_ROOT:-$HOME/linuxhome/.pixi}"
PIXI="${PIXI:-$PIXI_ROOT/bin/pixi}"
export PIXI_CACHE_DIR="${PIXI_CACHE_DIR:-${XDG_CACHE_HOME:-$HOME/linuxhome/.cache}/rattler}"  # .daicrc layout
cd "$REPO" || exit 1
git submodule update --init external/Cell2Map
# The umbrella share refuses pixi's file copies ("Operation not permitted"), so
# the environment lives next to the package cache in ~/linuxhome (~8 GB; the
# new DAIC's $HOME is 5 MB).
mkdir -p .pixi "$PIXI_ROOT/envs-detached" "$PIXI_CACHE_DIR"
printf 'detached-environments = "%s"\n' "$PIXI_ROOT/envs-detached" > .pixi/config.toml
CONDA_OVERRIDE_CUDA=12 apptainer exec --bind /tudelft.net:/tudelft.net --env PIXI_CACHE_DIR="$PIXI_CACHE_DIR" "$SIF" \
  "$PIXI" install -e cell2map --manifest-path "$REPO/pixi.toml" --frozen || exit 1
source slurm/cell2map_env.sh
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
c2m python scripts/cell2map/check_env.py
