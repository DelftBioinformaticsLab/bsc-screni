#!/bin/bash
#SBATCH --account=daic-eemcs-insy-prb
#SBATCH --partition=daic-eemcs-insy-prb,all
#SBATCH --qos=normal
#SBATCH --job-name=c2m-expdepth
#SBATCH --output=output/cell2map/logs/%x_%j.out
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G

# New DAIC. Expected depth and its spread per nucleus from the top-k maps
# (cell2map_06) and the cortical depth per MERFISH cell (depth_01 on the
# final-duco-spatial-grn branch). DEPTH_DIR must point at that run's folder.
# Submit from the repo root:
#   sbatch --dependency=afterok:<topk job> --export=ALL,DEPTH_DIR=<depth run> slurm/cell2map_07_expected_depth.sh
source slurm/cell2map_env.sh
: "${DEPTH_DIR:?set DEPTH_DIR to the cortical depth output folder (has cells.csv.gz)}"
c2m python -u scripts/cell2map/expected_depth.py \
  --maps "${C2M_OUT:-output/cell2map/maps_topk}/cell2map" --depth "$DEPTH_DIR" \
  --out "${EXP_OUT:-output/cell2map/expected_depth}"
