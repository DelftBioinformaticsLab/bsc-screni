#!/bin/bash
#SBATCH --account=daic-eemcs-insy-prb
#SBATCH --partition=daic-eemcs-insy-prb,all
#SBATCH --output=logs/%x_%A_%a.out
# job.sh prep|settings|summary|engines|engines_summary|larger_k|larger_k_summary|final_check|final_check_summary; paths come from submit.sh
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONWARNINGS=ignore
PY=$HOME/linuxhome/pyscreni/.pixi/envs/default/bin/python; i=${SLURM_ARRAY_TASK_ID:-0}
case $1 in
  prep) $PY code/prep.py "$RNA" "$MAP" "$OUT/prep" "$i" "$BLOCKS" ;;
  settings) $PY code/settings.py "$OUT/prep" "$OUT/scores" "$i" code/lambert.txt code/scenic.txt ;;
  engines) $PY code/engines.py "$OUT/prep" "$OUT/engines" "$i" code/lambert.txt code/scenic.txt ;;
  engines_summary) $PY code/engines_summary.py "$OUT/engines" > "$OUT/engines.txt" ;;
  larger_k) KS="50 100 150 200" FK="" MIN=250 $PY code/engines.py "$OUT/prep" "$OUT/larger_k" "$i" code/lambert.txt code/scenic.txt ;;
  larger_k_summary) $PY code/engines_summary.py "$OUT/larger_k" > "$OUT/larger_k.txt" ;;
  final_check) HVG=3000 KS="50 100 150 200" FK="" MIN=250 $PY code/engines.py "$OUT/prep" "$OUT/final_check" "$i" code/lambert.txt code/scenic.txt ;;
  final_check_summary) $PY code/engines_summary.py "$OUT/final_check" > "$OUT/final_check.txt" ;;
  summary) $PY code/summary.py "$OUT/scores" > "$OUT/summary.txt" ;;
esac
echo TASK-OK
