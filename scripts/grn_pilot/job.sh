#!/bin/bash
#SBATCH --account=daic-eemcs-insy-prb
#SBATCH --partition=daic-eemcs-insy-prb,all
#SBATCH --output=logs/%x_%A_%a.out
# job.sh read|fit|build|summary|modules|modules_summary|improve|improve_summary|ks|ks_summary|one|one_summary; paths come from submit.sh
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONWARNINGS=ignore NUMBA_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} NUMBA_CACHE_DIR=${TMPDIR:-/tmp}/nb_$SLURM_JOB_ID
PY=$HOME/linuxhome/pyscreni/.pixi/envs/default/bin/python; i=${SLURM_ARRAY_TASK_ID:-0}
case $1 in
  read) $PY code/read.py "$RNA" "$MAP" "$OUT/read" "$i" "$BLOCKS" "$DONORS" ;;
  fit) $PY code/fit.py "$PREP" "$OUT/fit" "$i" code/lambert.txt ;;
  build) $PY code/build.py "$OUT/read" "$OUT/fit" "$OUT/net" "$i" ;;
  modules) $PY code/modules.py "$OUT/net" "$OUT/fit" "$OUT/modules" "$i" ;;
  modules_summary) $PY code/modules_summary.py "$OUT/read" "$OUT/modules" > "$OUT/modules.txt" ;;
  improve) $PY code/improve.py "$PREP" "$FIT" "$OUT" "$i" code/lambert.txt code/collectri.txt ;;
  improve_summary) $PY code/improve_summary.py "$OUT" > "$OUT/summary.txt" ;;
  ks) $PY code/ks.py "$OUT/read" "$OUT/fit" "$OUT/ks" "$i" ;;
  ks_summary) $PY code/ks_summary.py "$OUT/ks" > "$OUT/ks.txt" ;;
  one) $PY code/one.py "$OUT/read" "$OUT/fit" "$OUT/one" "$i" ;;
  one_summary) $PY code/one_summary.py "$OUT/one" > "$OUT/one.txt" ;;
  summary) $PY code/summary.py "$OUT/read" "$OUT/net" > "$OUT/summary.txt" ;;
esac
echo TASK-OK
