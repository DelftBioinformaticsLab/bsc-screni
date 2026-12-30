#!/bin/bash
# bash submit_all.sh        all donors: networks, then CSI modules and their stability, per cell type as soon as it is ready
# bash submit_all.sh fake   the same steps on made-up data
set -euo pipefail
cd "$(dirname "$0")/.."; mkdir -p logs; S=/tudelft.net/staff-umbrella/ScReNI/dflam/grn-settings
export RNA=/tudelft.net/staff-umbrella/ScReNI/bsc-screni/data/seaad/SEAAD_MTG_RNAseq_final-nuclei.2024-02-13.h5ad OUT=all BLOCKS=16 DONORS=1000 TARGETS=0 PREP=$S/run/prep MAP; N=24
MAP=$(ls /tudelft.net/staff-umbrella/ScReNI/dflam/*/output/cell2map/maps/cell2map_all_donors.csv | head -1)
if [ "${1:-}" = fake ]; then RNA=$S/fake/f.h5ad MAP=$S/fake/m.csv OUT=fake_all BLOCKS=2 PREP=$S/fake/run/prep N=2; export KS="10 20 30 40" SIZES="100 60 45"; fi
[ -r "$RNA" ] && [ -r "$MAP" ] && [ -d "$PREP" ] || { echo "Can't read the input files. Run kinit first."; exit 1; }
[ -e "$OUT" ] && { echo "$OUT already exists; move it away first."; exit 1; }
a=$(sbatch --parsable -J al-read -c 2 --mem=48G -t 1:00:00 -a 0-$((BLOCKS - 1)) code/job.sh read)
b=$(sbatch --parsable -J al-fit -c 16 --mem=100G -t 1:00:00 -a 0-$((N - 1)) code/job.sh fit)
c=$(sbatch --parsable -J al-build -c 16 --mem=160G -t 8:00:00 -a 0-$((N - 1)) -d afterok:$a:$b code/job.sh build)
d=$(sbatch --parsable -J al-mod -c 4 --mem=32G -t 2:00:00 -a 0-$((N - 1)) -d aftercorr:$c code/job.sh modules)
e=$(sbatch --parsable -J al-sum -c 1 --mem=4G -t 0:10:00 -d afterany:$d code/job.sh modules_summary)
h=$(sbatch --parsable -J al-ks -c 16 --mem=160G -t 6:00:00 -a 0-$((N - 1)) -d afterok:$a:$b code/job.sh ks)
j=$(sbatch --parsable -J al-ksum -c 1 --mem=4G -t 0:10:00 -d afterany:$h code/job.sh ks_summary)
echo "submitted: $a $b $c $d $e $h $j"
