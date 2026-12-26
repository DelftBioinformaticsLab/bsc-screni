# GRN method benchmark (scMultiSim) and rerun of the ScReNI stability thesis

## Rule, written before any score was seen (2026-12-25)
Primary score: AUPRC ratio (AUPRC / share of true edges) per cell over regulator x target pairs, on the
**wide, observed-count** simulations (50 regulators, technical noise), averaged over cells, then over 3 seeds.
1. Per method take the k with the best primary score; k must also be no worse than its neighbours in the grid by more than the seed spread.
2. The simplest method within one seed standard deviation of the best one wins. Simple to complex:
   correlation, ridge, NeighbourNet, random forest.
3. A cell-specific method must also beat the same score from one global network, or cell-specific networks are not worth using.
Secondary: early precision ratio, whether the weight follows the true change across cells, runtime.

## Methods
| name | what |
|---|---|
| random | random weights |
| global_pearson, global_ridge, global_genie3, global_grnboost2 | one network for all cells |
| scenic_nomotif | GRNBoost2 regulons (top targets per TF) x AUCell activity. SCENIC **without** its motif step: simulated genes have no motifs |
| lioness_pearson | LIONESS on Pearson correlation |
| knn_pearson, knn_spearman | correlation within the k nearest cells |
| knn_ridge | ridge on regulators only, penalty by leave-one-out CV per target |
| kscreni_rf | as in kScReNI: raw counts, all genes as predictors, 100 trees, sqrt |
| kscreni_rf_tf | same forest, log-normalised, regulators only |
| neighbournet | the authors' R package (regulators as predictors) |

kNN cells come from PCA on log-normalised counts and are shared by all knn/kscreni rows; NeighbourNet builds its own.
