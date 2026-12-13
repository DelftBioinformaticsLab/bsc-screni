#!/bin/bash
#SBATCH --account=daic-eemcs-insy-prb
#SBATCH --partition=daic-eemcs-insy-prb,all
#SBATCH --job-name=depth-compute
#SBATCH --time=1:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output=output/depth/logs/%x_%j.out
# Cortical depth for every MERFISH cell (scripts/depth/cortical_depth.py).
# Submit from the repo root:  sbatch slurm/depth_01_compute.sh [--sections S1 S2 ...]
# Python: a venv with numpy, scipy, pandas, h5py, anndata, matplotlib
# (DEPTH_PY, default ~/linuxhome/venvs/probe/bin/python).
set -euo pipefail
PY="${DEPTH_PY:-$HOME/linuxhome/venvs/probe/bin/python}"
OUT="${DEPTH_OUT:-output/depth/run}"
echo "Job $SLURM_JOB_ID on $(hostname), $(date), commit $(git rev-parse --short HEAD)"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
srun "$PY" -I scripts/depth/cortical_depth.py --out "$OUT" --plots "$@"
echo "done $(date)"
