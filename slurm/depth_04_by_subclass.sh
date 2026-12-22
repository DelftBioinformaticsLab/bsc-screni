#!/bin/bash
#SBATCH --account=daic-eemcs-insy-prb
#SBATCH --partition=daic-eemcs-insy-prb,all
#SBATCH --job-name=depth-by-subclass
#SBATCH --time=0:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --output=output/depth/logs/%x_%j.out
# Depth per subclass, mapped nuclei against MERFISH cells, pooled over donors
# (scripts/depth/depth_by_subclass.py). Submit from the repo root:
#   sbatch --export=ALL,MAPS=<cell2map maps folder>,DEPTH_DIR=output/depth/run_v2[,EXPECTED=<dir>] slurm/depth_04_by_subclass.sh
set -euo pipefail
PY="${DEPTH_PY:-$HOME/linuxhome/venvs/probe/bin/python}"
: "${MAPS:?set MAPS}" "${DEPTH_DIR:?set DEPTH_DIR}"
EXTRA=()
[ -n "${EXPECTED:-}" ] && EXTRA=(--expected "$EXPECTED")
echo "Job $SLURM_JOB_ID on $(hostname), $(date), commit $(git rev-parse --short HEAD)"
srun "$PY" -I scripts/depth/depth_by_subclass.py --maps "$MAPS" --depth "$DEPTH_DIR" \
  --out "${SUB_OUT:-$DEPTH_DIR/by_subclass}" "${EXTRA[@]}" "$@"
echo "done $(date)"
