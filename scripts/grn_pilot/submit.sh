#!/bin/bash
# bash submit.sh        pilot: every nucleus of 3 random donors
# bash submit.sh fake   the same steps on made-up data
set -euo pipefail
cd "$(dirname "$0")/.."; mkdir -p logs; S=/tudelft.net/staff-umbrella/ScReNI/dflam/grn-settings
export RNA=/tudelft.net/staff-umbrella/ScReNI/bsc-screni/data/seaad/SEAAD_MTG_RNAseq_final-nuclei.2024-02-13.h5ad OUT=run BLOCKS=16 DONORS=3 PREP=$S/run/prep MAP; N=24
MAP=$(ls /tudelft.net/staff-umbrella/ScReNI/dflam/*/output/cell2map/maps/cell2map_all_donors.csv | head -1)
if [ "${1:-}" = fake ]; then RNA=$S/fake/f.h5ad MAP=$S/fake/m.csv OUT=fake BLOCKS=12 PREP=$S/fake/run/prep N=2; fi
[ -r "$RNA" ] && [ -r "$MAP" ] && [ -d "$PREP" ] || { echo "Can't read the input files. Run kinit first."; exit 1; }
[ -e "$OUT" ] && { echo "$OUT already exists; move it away first."; exit 1; }
a=$(sbatch --parsable -J pi-read -c 2 --mem=48G -t 1:00:00 -a 0-$((BLOCKS - 1)) code/job.sh read)
b=$(sbatch --parsable -J pi-fit -c 16 --mem=100G -t 1:00:00 -a 0-$((N - 1)) code/job.sh fit)
c=$(sbatch --parsable -J pi-build -c 16 --mem=100G -t 6:00:00 -a 0-$((N - 1)) -d afterok:$a:$b code/job.sh build)
d=$(sbatch --parsable -J pi-sum -c 1 --mem=4G -t 0:10:00 -d afterany:$c code/job.sh summary)
echo "submitted: $a $b $c $d"
