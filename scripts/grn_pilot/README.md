# Pilot: one ridge network per nucleus on SEA-AD

Every nucleus of 3 donors, drawn at random with the project's seed. Depth, diagnosis and AD scores aren't read, so nothing here can steer how modules are defined.
Settings (decided 2026-12-30): k = 100 from the same donor plus the nucleus itself, 3,000 variable genes and 20 components for neighbours, genes seen in at least 5% of a cell type's nuclei, Lambert 2018 TFs, one ridge penalty per cell type. Donors with 100 nuclei or fewer of a cell type are left out for that type.

`read.py` (counts), `fit.py` (what donors share), `build.py` (networks, recipe, timing of plain kScReNI), `summary.py` (totals per cell type). `bash submit.sh fake` first, then `bash submit.sh`.
A full network is about 1,000 x 14,500 numbers, so only the recipe is kept: the row numbers of each nucleus's neighbours and the penalty. `build.py` checks that a network rebuilt from it is identical.

## All donors, and TF modules (rules written before any score, 2026-12-31)
The pilot's networks hardly agree between donors: about 1% of a TF's 50 strongest targets are shared. `submit_all.sh` builds the networks for all donors and tests two causes: too little data per donor (do averages over more donors agree better?) and the neighbour step (does one network per donor from all its nuclei agree better?).
**Modules** (`modules.py`): TFs are grouped by the connection specificity index of their target weights, with average-linkage clustering; the number of modules (2 to 20) has the best silhouette. It takes any table of TFs x something, so it also works on regulon scores.
**Stability rule, proposed:** modules become the main test only if half of the donors against the other half gives an adjusted Rand index of at least 0.5 in a cell type. Otherwise regulons stay the main test.
