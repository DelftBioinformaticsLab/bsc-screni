#!/bin/bash
# bash submit_one.sh [fake]   Does a nucleus's own difference come back? Uses what submit_all.sh stored.
set -euo pipefail
cd "$(dirname "$0")/.."; export OUT=all; N=24
if [ "${1:-}" = fake ]; then export OUT=fake_all KS="10 20 30 40"; N=2; fi
[ -d "$OUT/read" ] && [ -d "$OUT/fit" ] || { echo "Run submit_all.sh first."; exit 1; }
[ -e "$OUT/one" ] && { echo "$OUT/one already exists; move it away first."; exit 1; }
a=$(sbatch --parsable -J on-run -c 16 --mem=160G -t 3:00:00 -a 0-$((N - 1)) code/job.sh one)
b=$(sbatch --parsable -J on-sum -c 1 --mem=4G -t 0:10:00 -d afterany:$a code/job.sh one_summary)
echo "submitted: $a $b"
