#!/bin/bash
#SBATCH --account=daic-eemcs-insy-prb
#SBATCH --partition=daic-eemcs-insy-prb,all
#SBATCH --job-name=depth-suite
#SBATCH --time=1:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=96G
#SBATCH --output=output/depth/logs/%x_%j.out
# After the sensitivity array: sensitivity + held-out summary, the method
# comparison (paired, independent order, curvature) on the baseline, and the
# circularity null depths. Pooled outputs only.
set -euo pipefail
PY="${DEPTH_PY:-$HOME/linuxhome/venvs/probe/bin/python}"
ROOT="${SENS_OUT:-output/depth/sensitivity}"
MAPS=/tudelft.net/staff-umbrella/ScReNI/dflam/bsc-screni-cell2map/output/cell2map/maps_topk/cell2map
echo "Job $SLURM_JOB_ID on $(hostname), commit $(git rev-parse --short HEAD)"
srun "$PY" -I scripts/depth/sensitivity_summary.py --root "$ROOT" ${REVIEW:+--review "$REVIEW"}
srun "$PY" -I scripts/depth/compare_methods.py --run "$ROOT/base"
srun "$PY" -I scripts/depth/null_depths.py --maps "$MAPS" --depth "$ROOT/base" --out output/depth/null --k 100
