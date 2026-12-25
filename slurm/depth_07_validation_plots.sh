#!/bin/bash
#SBATCH --account=daic-eemcs-insy-prb
#SBATCH --partition=daic-eemcs-insy-prb,all
#SBATCH --job-name=depth-validation-plots
#SBATCH --time=1:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --output=output/depth/logs/%x_%j.out
# Depth validation figures (scripts/depth/plot_depth_validation.py):
# hold-out error + a few sections per subclass. Writes <run>/validation_plots/.
set -euo pipefail
PY="${DEPTH_PY:-$HOME/linuxhome/venvs/probe/bin/python}"
RUN="${DEPTH_OUT:-output/depth/run_v4}"
C2M=/tudelft.net/staff-umbrella/ScReNI/dflam/bsc-screni-cell2map/output/cell2map
echo "Job $SLURM_JOB_ID on $(hostname), $(date), commit $(git rev-parse --short HEAD)"
srun "$PY" -I scripts/depth/plot_depth_validation.py --run "$RUN" \
  --validation "$C2M/validation_all" --n-sections "${N_SECTIONS:-4}" ${ALL_SECTIONS:+--all-sections} ${NUMBERING_RUN:+--numbering-run $NUMBERING_RUN} ${BORDERS:+--borders}
