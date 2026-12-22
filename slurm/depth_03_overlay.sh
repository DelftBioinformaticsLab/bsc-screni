#!/bin/bash
#SBATCH --account=daic-eemcs-insy-prb
#SBATCH --partition=daic-eemcs-insy-prb,all
#SBATCH --job-name=depth-overlay
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --output=output/depth/logs/%x_%j.out
# Mapped nuclei on each section with its pia and white-matter borders
# (scripts/depth/plot_mapped_overlay.py). Submit from the repo root:
#   sbatch --export=ALL,MAPS=<cell2map maps folder>,DEPTH_DIR=output/depth/run_v2[,EXPECTED=<dir>] slurm/depth_03_overlay.sh
set -euo pipefail
PY="${DEPTH_PY:-$HOME/linuxhome/venvs/probe/bin/python}"
: "${MAPS:?set MAPS}" "${DEPTH_DIR:?set DEPTH_DIR}"
EXTRA=()
[ -n "${EXPECTED:-}" ] && EXTRA=(--expected "$EXPECTED")
echo "Job $SLURM_JOB_ID on $(hostname), $(date), commit $(git rev-parse --short HEAD)"
srun "$PY" -I scripts/depth/plot_mapped_overlay.py --maps "$MAPS" --depth "$DEPTH_DIR" \
  --out "${OVERLAY_OUT:-$DEPTH_DIR/overlay}" "${EXTRA[@]}" "$@"
echo "done $(date)"
