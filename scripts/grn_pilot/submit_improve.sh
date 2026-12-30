#!/bin/bash
# bash submit_improve.sh [fake]   needs the pilot's fits (submit.sh)
set -euo pipefail
cd "$(dirname "$0")/.."; mkdir -p logs; S=/tudelft.net/staff-umbrella/ScReNI/dflam/grn-settings; export PREP=$S/run/prep FIT=run/fit OUT=improve; N=24
if [ "${1:-}" = fake ]; then PREP=$S/fake/run/prep FIT=fake_all/fit OUT=fake_improve N=2; fi
[ -d "$PREP" ] && [ -d "$FIT" ] || { echo "Run submit.sh first."; exit 1; }
[ -e "$OUT" ] && { echo "$OUT already exists; move it away first."; exit 1; }
a=$(sbatch --parsable -J im-run -c 16 --mem=150G -t 4:00:00 -a 0-$((N - 1)) code/job.sh improve)
b=$(sbatch --parsable -J im-sum -c 1 --mem=4G -t 0:10:00 -d afterany:$a code/job.sh improve_summary)
echo "submitted: $a $b"
