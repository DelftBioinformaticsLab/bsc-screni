# Which settings does SEA-AD itself support?

Chooses the number of variable genes, PCA components, neighbours, the detection cut-off and the TF list on SEA-AD RNA (27 donors), without reading cortical depth or AD status.
`bash submit.sh` on the DAIC runs everything; `summary.txt` holds pooled numbers only (means over donors, subclasses with at least 10 donors).

**Neighbours.** Every count goes to part A (80%) or part B (20%) at random, so their noise is independent (count splitting, molecular cross-validation).
Neighbours are chosen on A within the donor and subclass. Their mean predicts B of the cell itself. Score: squared error removed compared with the donor's mean, every gene weighted equally.
Tested: 500, 1,000, 2,000, 3,000, 5,000 variable genes and 2,000 random ones; 10, 20, 30, 50 components; k = 10, 20, 30, 50, 100.

**Regulators.** Ridge on a cell's neighbours predicts the cell itself, which is left out of its own neighbourhood. Regulators: Lambert 2018 (1,639 TFs), SCENIC (1,892),
Lambert with shuffled cells, and as many other genes that are detected equally often. Targets are genes on neither list.

## Rules (written before any SEA-AD score was seen, 2026-12-30)
1. **Variable genes, components:** the smallest number that loses at most one standard error (over subclasses) against the best setting.
2. **k:** main k is the best of 20, 30 and 50 for ridge with Lambert TFs; the other two are the robustness check. If all are within one standard error: 30.
3. **Cut-off:** the lowest detection rate from which on neighbours beat the donor mean by more than two standard errors in most subclasses.
4. **TF list:** Lambert, unless SCENIC predicts better by more than one standard error at the main k.
5. **Is there signal?** Lambert TFs must predict better than shuffled ones by more than two standard errors. If not, that is reported and discussed before any network is made.

What it can't show: that a TF really regulates a gene. If other genes predict as well as TFs, prediction reflects shared cell state, and the TF list rests on biology, not on this test.
Neighbours are drawn from at most 1,000 cells per donor and subclass, and k is judged on 80% of the counts, so k may come out slightly high for full data.

## Follow-up: ridge's penalty, and plain kScReNI (`engines.py`, rules written before any score, 2026-12-30)
The first test showed that ridge predicts a hidden SEA-AD cell 0.7 to 1.2% worse than its neighbours' plain average, so its penalty is probably too weak too often. It also scored every k against its own average, so ks couldn't be compared.
Now everything is scored against the donor's average. Neighbours: 5,000 variable genes, 20 components, 5% cut-off (rules 1 and 3 above).

- **own:** each cell and gene picks its own penalty from 20 to 100 cells (as before, but "no regulators" is now allowed too). **cell:** one per cell. **gene:** one per gene. **one:** one for all. Shared ones are chosen on half of the donors and tested on the other half.
- **plain kScReNI:** raw counts, all detected genes except the target as predictors, 100 full-size trees, sqrt(genes) per split. 4 cells per donor and 120 genes, k = 30 and 50. The others are scored on the same cells and genes.
- `../grn_benchmark/run_penalty.py` does the same on the simulated changing links (`full300`, `full700`, `fullgroup300`, and `wide300` with 1,000 TFs), plus fixed penalties, which are only for insight.

**Rules.** (1) Take the way of choosing the penalty that predicts best on SEA-AD with SCENIC TFs at its best k; within one standard error, the simplest (one, gene, cell, own). It may not find fewer changed links in the simulations than `own` by more than one standard deviation over seeds.
(2) k is the smallest within one standard error of the best for that choice. (3) Ridge stays the main method. If plain kScReNI beats it by more than two standard errors on SEA-AD and also finds more changed links, that goes to Duco.

## Larger k, and more simulations with 1,000 TFs (rules written before any score, 2026-12-30)
Duco chose one shared penalty. `submit_larger_k.sh` compares k = 50, 100, 150 and 200, for donors with at least 250 nuclei of the cell type, so that every k uses the same donors.
**k:** the smallest k that is at most one standard error (of the difference per cell type) below the best, with one shared penalty and SCENIC TFs. If 200 is still best, no larger k is tried: 200 neighbours is most of what many donors have, and the network stops being the cell's own. Then the choice goes to Duco.
**1,000 TFs:** 15 new simulated datasets (`wide300`, seeds 5 to 19; seeds 0 to 4 suggested the questions and don't count). Main question: does one shared penalty find more changed links than the extremely strong one (1e6, practically correlation), averaged over k = 30 and 50? Yes if the mean difference is above two standard errors. Second question, same rule: does a fixed penalty of 100 beat the shared one?

## Check with the final settings (rules written before any score, 2026-12-30)
Duco chose 3,000 variable genes for finding neighbours and Lambert 2018 as the TF list. k and the shared penalty were chosen with 5,000 genes, so `submit_final_check.sh` repeats `submit_larger_k.sh` with 3,000; Lambert now counts.
**k:** 100 stays if it is at most one standard error (of the difference per cell type) below the best; otherwise the smallest k that is. **Penalty:** one shared penalty stays if it beats separate ones by more than two standard errors at that k.
It also lists the Lambert names that aren't in the data, because genes get renamed (ARNTL is now BMAL1).
