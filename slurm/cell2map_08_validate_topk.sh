#!/bin/bash
#SBATCH --account=daic-eemcs-insy-prb
#SBATCH --partition=daic-eemcs-insy-prb,all
#SBATCH --qos=normal
#SBATCH --job-name=c2m-val-topk
#SBATCH --output=output/cell2map/logs/%x_%A_%a.out
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --array=0-26%6

# New DAIC. The 5% MERFISH hold-out again (same seed, so the same held-out
# cells as validation_all), Cell2Map only, donor scope, now keeping the 50
# most likely reference cells per held-out cell. Used to compare argmax depth
# with expected (probability-weighted) depth (scripts/depth/argmax_vs_expected.py
# on the final branch). Writes output/cell2map/validation_topk/<donor>_{cells,summary}.csv
# and <donor>_topk.npz.
source slurm/cell2map_env.sh
c2m python -u scripts/cell2map/validate_holdout.py --donor-index "$SLURM_ARRAY_TASK_ID" \
  --methods cell2map --scopes donor --topk 50 --out output/cell2map/validation_topk
