#!/bin/bash
# bash submit.sh        all of SEA-AD (24 subclasses)
# bash submit.sh fake   the same steps on made-up data
set -euo pipefail
cd "$(dirname "$0")/.."; mkdir -p logs
export RNA=/tudelft.net/staff-umbrella/ScReNI/bsc-screni/data/seaad/SEAAD_MTG_RNAseq_final-nuclei.2024-02-13.h5ad OUT=run BLOCKS=16 MAP; N=24
MAP=$(ls /tudelft.net/staff-umbrella/ScReNI/dflam/*/output/cell2map/maps/cell2map_all_donors.csv | head -1)
if [ "${1:-}" = fake ]; then RNA=fake/f.h5ad MAP=fake/m.csv OUT=fake/run BLOCKS=2 N=2; fi
[ -r "$RNA" ] && [ -r "$MAP" ] || { echo "Can't read the input files. Run kinit first."; exit 1; }
[ -e "$OUT" ] && { echo "$OUT already exists; move it away first."; exit 1; }
a=$(sbatch --parsable -J set-prep -c 2 --mem=48G -t 1:00:00 -a 0-$((BLOCKS - 1)) code/job.sh prep)
b=$(sbatch --parsable -J set-score -c 16 --mem=100G -t 2:00:00 -a 0-$((N - 1)) -d afterok:$a code/job.sh settings)
c=$(sbatch --parsable -J set-sum -c 1 --mem=4G -t 0:10:00 -d afterany:$b code/job.sh summary)
echo "submitted: $a $b $c"
