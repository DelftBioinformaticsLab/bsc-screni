#!/bin/bash
#SBATCH --account=daic-eemcs-insy-prb
#SBATCH --partition=daic-eemcs-insy-prb,all
#SBATCH --qos=normal
#SBATCH --job-name=c2m-topk
#SBATCH --output=output/cell2map/logs/%x_%A_%a.out
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --array=0-26%6

# New DAIC. Re-run the Cell2Map mapping for one donor per task (index into
# data/cell2map/donors.txt) and keep the K most likely MERFISH cells per
# nucleus, for an expected depth with a spread. Same settings as
# cell2map_03_map_array.sh; writes to a separate folder so the first maps stay.
# Submit from the repo root:  mkdir -p output/cell2map/logs && sbatch slurm/cell2map_06_topk_array.sh
# Pilot first:                sbatch --array=0 slurm/cell2map_06_topk_array.sh --max-nuclei 300
source slurm/cell2map_env.sh
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
c2m python -u -c "import torch; x=torch.ones(64,64,device='cuda'); print('torch', torch.__version__, 'cuda ok', float((x@x).sum()))" || exit 1
c2m python -u scripts/cell2map/map_donor.py --donor-index "$SLURM_ARRAY_TASK_ID" \
  --methods cell2map --topk "${TOPK:-50}" --out "${C2M_OUT:-output/cell2map/maps_topk}" "$@"
echo "done $(date)"
