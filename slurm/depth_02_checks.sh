#!/bin/bash
#SBATCH --account=daic-eemcs-insy-prb
#SBATCH --partition=daic-eemcs-insy-prb,all
#SBATCH --job-name=depth-checks
#SBATCH --time=0:40:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --output=output/depth/logs/%x_%j.out
# Checks 1-4 on the computed depth (scripts/depth/depth_checks.py).
set -euo pipefail
PY="${DEPTH_PY:-$HOME/linuxhome/venvs/probe/bin/python}"
RUN="${DEPTH_OUT:-output/depth/run}"
C2M=/tudelft.net/staff-umbrella/ScReNI/dflam/bsc-screni-cell2map/output/cell2map
echo "Job $SLURM_JOB_ID on $(hostname), $(date), commit $(git rev-parse --short HEAD)"
srun "$PY" -I scripts/depth/depth_checks.py --depth "$RUN" \
  --maps "$C2M/maps/cell2map_all_donors.csv" --validation "$C2M/validation_all" --out "$RUN/checks"
