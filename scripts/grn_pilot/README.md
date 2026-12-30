# Pilot: one ridge network per nucleus on SEA-AD

Every nucleus of 3 donors, drawn at random with the project's seed. Depth, diagnosis and AD scores aren't read, so nothing here can steer how modules are defined.
Settings (decided 2026-12-30): k = 100 from the same donor plus the nucleus itself, 3,000 variable genes and 20 components for neighbours, genes seen in at least 5% of a cell type's nuclei, Lambert 2018 TFs, one ridge penalty per cell type. Donors with 100 nuclei or fewer of a cell type are left out for that type.

`read.py` (counts), `fit.py` (what donors share), `build.py` (networks, recipe, timing of plain kScReNI), `summary.py` (totals per cell type). `bash submit.sh fake` first, then `bash submit.sh`.
A full network is about 1,000 x 14,500 numbers, so only the recipe is kept: the row numbers of each nucleus's neighbours and the penalty. `build.py` checks that a network rebuilt from it is identical.

## All donors, and TF modules (rules written before any score, 2026-12-31)
The pilot's networks hardly agree between donors: about 1% of a TF's 50 strongest targets are shared. `submit_all.sh` builds the networks for all donors and tests two causes: too little data per donor (do averages over more donors agree better?) and the neighbour step (does one network per donor from all its nuclei agree better?).
**Modules** (`modules.py`): TFs are grouped by the connection specificity index of their target weights, with average-linkage clustering; the number of modules (2 to 20) has the best silhouette. It takes any table of TFs x something, so it also works on regulon scores.
**Stability rule, proposed:** modules become the main test only if half of the donors against the other half gives an adjusted Rand index of at least 0.5 in a cell type. Otherwise regulons stay the main test.

## Getting more signal (`submit_improve.sh`, rules written before any score, 2026-12-31)
On the sample of the settings test (at most 1,000 nuclei per donor, 27 donors). **A:** networks made with k = 100, k = 300, all nuclei of a donor, the amount of RNA removed, the 20 components removed (what choosing similar neighbours does), and groups of 10 nuclei averaged. Judged by agreement between two halves of the donors and by known targets (CollecTRI, 41,905 pairs with Lambert TFs). **B:** a network per nucleus that starts from the cell type's network, learned from the other half of the donors, and only learns the difference from its own neighbours.
**Rule:** a change is adopted only if two halves of the donors agree better in most cell types and known targets don't get worse (A), or if it predicts hidden nuclei better by more than two standard errors (B). CollecTRI is only used for judging, never for building a network.

## Which k gives networks that repeat (`ks.py`, part of `submit_all.sh`, rules written before any score, 2026-12-31)
`submit_improve.sh` is not run: Duco keeps the method (own donor only, RNA only, one network per nucleus) and only reopens k. For k = 50, 100, 200, 400 and all nuclei of the half, with equally many nuclei everywhere: halves of one donor against halves of different donors (disagreement within a donor is noise; what comes on top between donors is a real or technical donor difference), and whether what makes one nucleus differ from its donor's average comes back in a second, separate set of neighbours.
**Rule:** k stays 100 unless a larger k agrees better between halves of the same donor in at least three quarters of the cell types **and** the nucleus's own difference comes back at least as well. "All nuclei" is only a reference, since it isn't a network per nucleus.

**2026-12-31, after the first scores:** part 2 of `ks.py` was wrong. Dealing one list of 2k neighbours into two sets pushes the sets apart, so it came out negative at every k, and more so at a larger k, and the random control didn't remove that. `one.py` (`submit_one.sh`) replaces it: the donor's nuclei are split into two halves first, and a nucleus gets k neighbours from each. On made-up data it gives 0 without own signal and 0.18 to 0.64 with it. The rule for k is unchanged and now uses this check.
