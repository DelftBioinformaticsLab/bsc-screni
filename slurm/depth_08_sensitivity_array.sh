#!/bin/bash
#SBATCH --account=daic-eemcs-insy-prb
#SBATCH --partition=daic-eemcs-insy-prb,all
#SBATCH --job-name=depth-sens
#SBATCH --array=0-27%8
#SBATCH --time=8:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --output=output/depth/logs/%x_%A_%a.out
# One depth run per row of config/depth_sensitivity_variants.tsv (one setting
# changed from the baseline per row). Writes output/depth/sensitivity/<name>/.
set -euo pipefail
PY="${DEPTH_PY:-$HOME/linuxhome/venvs/probe/bin/python}"
ROOT="${SENS_OUT:-output/depth/sensitivity}"
line=$(grep -v '^#' config/depth_sensitivity_variants.tsv | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
name=$(cut -f1 <<<"$line"); px=$(cut -f2 <<<"$line"); sets=$(cut -f3 <<<"$line"); extra=$(cut -f4 -s <<<"$line")
echo "Job $SLURM_JOB_ID task $SLURM_ARRAY_TASK_ID: $name px=$px set=[$sets] on $(hostname), commit $(git rev-parse --short HEAD)"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
# shellcheck disable=SC2086
srun "$PY" -I scripts/depth/cortical_depth.py --out "$ROOT/$name" --px "$px" ${sets:+--set $sets} $extra
echo "done $(date)"
