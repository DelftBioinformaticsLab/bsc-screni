#!/bin/bash
#SBATCH --account=daic-eemcs-insy-prb
#SBATCH --partition=daic-eemcs-insy-prb,all
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=logs/%x_%A_%a.out
# One line of a task file per array task: sbatch -a 1-N job.sh tasks.txt (paths relative to the submit folder)
set -euo pipefail
export NUMBA_NUM_THREADS=$SLURM_CPUS_PER_TASK NUMBA_CACHE_DIR=${TMPDIR:-/tmp}/nb_$SLURM_JOB_ID OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PATH=$HOME/linuxhome/forest/.pixi/envs/default/bin:$PATH
cmd=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$1")
echo "$SLURM_JOB_ID $(hostname) :: $cmd"
eval "$cmd"
echo TASK-OK
