#!/bin/bash
# bash submit_larger_k.sh [fake]   needs run/prep from submit.sh
set -euo pipefail
cd "$(dirname "$0")/.."; mkdir -p logs; export OUT=run; N=24; [ "${1:-}" = fake ] && { OUT=fake/run; N=2; }
[ -d "$OUT/prep" ] || { echo "Run submit.sh first."; exit 1; }
[ -e "$OUT/larger_k" ] && { echo "$OUT/larger_k already exists; move it away first."; exit 1; }
b=$(sbatch --parsable -J k-score -c 16 --mem=100G -t 3:00:00 -a 0-$((N - 1)) code/job.sh larger_k)
c=$(sbatch --parsable -J k-sum -c 1 --mem=4G -t 0:10:00 -d afterany:$b code/job.sh larger_k_summary)
echo "submitted: $b $c"
