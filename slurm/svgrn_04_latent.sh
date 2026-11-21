#!/bin/bash
#SBATCH --job-name=svgrn-latent
#SBATCH --output=slurm/out/%j_svgrn_latent.out
#SBATCH --error=slurm/out/%j_svgrn_latent.out
#SBATCH --partition=general
#SBATCH --qos=short
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:a40:1

# SVGRN with expression-derived positions instead of spatial coordinates
# (variants latent_knn and latent_pca of run_svgrn.py), on a dataset that
# already has targets and the other methods' predictions; rescored at the end.
#   DS=g110_c2k_n01 sbatch slurm/svgrn_04_latent.sh
#   SIM=/tudelft.net/staff-umbrella/ScReNI/dflam/svgrn_sim_gen DS=g110_c2k_n0.1_s0 OUT=output/svgrn_eval/gen/g110_c2k_n0.1_s0 sbatch slurm/svgrn_04_latent.sh
source slurm/svgrn_env.sh
[ -s "$OUT/targets.txt" ] || { echo "no targets in $OUT: run svgrn_01_run.sh first"; exit 1; }
for v in ${VARIANTS:-latent_knn latent_pca}; do
  sv python -u scripts/svgrn_eval/run_svgrn.py --data "$SIM/$DS" --targets "$OUT/targets.txt" \
    --out "$OUT" --variant "$v" > "$OUT/log_$v.txt" 2>&1 || { echo "variant $v failed:"; tail -20 "$OUT/log_$v.txt"; }
  grep -E "^stage|^latent|Traceback|Error" "$OUT/log_$v.txt" | tail -6
done
sv python -u scripts/svgrn_eval/score.py --data "$SIM/$DS" --out "$OUT"
