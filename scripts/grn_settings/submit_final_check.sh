#!/bin/bash
# bash submit_final_check.sh [fake]   needs run/prep from submit.sh
set -euo pipefail
cd "$(dirname "$0")/.."; mkdir -p logs; export OUT=run; N=24; [ "${1:-}" = fake ] && { OUT=fake/run; N=2; }
[ -d "$OUT/prep" ] || { echo "Run submit.sh first."; exit 1; }
[ -e "$OUT/final_check" ] && { echo "$OUT/final_check already exists; move it away first."; exit 1; }
b=$(sbatch --parsable -J fin-score -c 16 --mem=100G -t 3:00:00 -a 0-$((N - 1)) code/job.sh final_check)
c=$(sbatch --parsable -J fin-sum -c 1 --mem=4G -t 0:10:00 -d afterany:$b code/job.sh final_check_summary)
echo "submitted: $b $c"
