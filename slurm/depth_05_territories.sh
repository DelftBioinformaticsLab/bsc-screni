#!/bin/bash
#SBATCH --account=daic-eemcs-insy-prb
#SBATCH --partition=daic-eemcs-insy-prb,all
#SBATCH --job-name=depth-territories
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --output=output/depth/logs/%x_%j.out
# Layer and subclass territories per section with the mapped nuclei
# (scripts/depth/plot_territories.py). Submit from the repo root:
#   sbatch --export=ALL,MAPS=<cell2map maps folder>,DEPTH_DIR=output/depth/run_v2 slurm/depth_05_territories.sh
set -euo pipefail
PY="${DEPTH_PY:-$HOME/linuxhome/venvs/probe/bin/python}"
: "${MAPS:?set MAPS}" "${DEPTH_DIR:?set DEPTH_DIR}"
echo "Job $SLURM_JOB_ID on $(hostname), $(date), commit $(git rev-parse --short HEAD)"
srun "$PY" -I scripts/depth/plot_territories.py --maps "$MAPS" --depth "$DEPTH_DIR" \
  --out "${TERR_OUT:-$DEPTH_DIR/territories}" "$@"
echo "done $(date)"
