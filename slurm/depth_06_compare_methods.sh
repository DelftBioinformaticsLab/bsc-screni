#!/bin/bash
#SBATCH --account=daic-eemcs-insy-prb
#SBATCH --partition=daic-eemcs-insy-prb,all
#SBATCH --job-name=depth-compare-methods
#SBATCH --time=0:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --output=output/depth/logs/%x_%j.out
# Equidistant vs Laplace vs µm from pia on one run (scripts/depth/compare_methods.py).
# Pooled output only: <run>/compare_methods.json.
set -euo pipefail
PY="${DEPTH_PY:-$HOME/linuxhome/venvs/probe/bin/python}"
RUN="${DEPTH_OUT:-output/depth/run_v3}"
echo "Job $SLURM_JOB_ID on $(hostname), $(date), commit $(git rev-parse --short HEAD)"
srun "$PY" -I scripts/depth/compare_methods.py --run "$RUN"
