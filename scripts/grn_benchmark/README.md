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

## Signed forest (added 2026-12-26, after the first scores)
`signed_forest.py` is a compiled forest (numba, parallel over cells) whose split gain carries the direction of the split,
so weights can be negative. `test_signed_forest.py` checks it against scikit-learn. `run_signed_forest.py` compares trees,
leaf size, depth, split type and k; `sum_forest.py` summarises. AUPRC ratio after averaging over cells, wide, observed counts, 3 seeds:

| method | k=50 | k=200 |
|---|---|---|
| correlation | 1.32 | 2.38 |
| signed forest, 500 trees, leaf 5 | 1.26 | 2.01 |
| ridge | 1.25 | 1.86 |
| unsigned forest, 500 trees, leaf 1 | 1.06 | 1.25 |

100, 500 and 2,000 trees score the same. `sign_check.py`: about half of the true repressors still get a plus with every
method (wide, observed counts, k=100). `forest_trend.py` and `curves.py` use invented data.
The global networks in the methods table are references only: the project needs one network per cell.

## Main test: links that change (rules written 2026-12-28, before any score was seen)
`simulate_change.py` makes one subtype with links that change with cortical depth or in AD donors, TFs that rise together,
24 donors of different quality (worse in AD) and 25% repression. Neighbours always come from the same donor. k = 20, 30, 50.
1. **Primary score:** of the 30 links with the largest change, the share that truly changes, averaged over depth and AD. Observed counts,
   300 cells per donor, 25% repression, mean of 5 seeds. Per method the best k.
2. **No inventing:** at p < 0.05, at most 10% of the pairs in genes without a change may come out, for depth and for AD.
   A method above that can't win.
3. The method must beat the same method on shuffled data (TF levels swapped within donor and depth bin).
4. **Ties:** if the paired difference with the best is within one seed standard deviation, the simplest wins:
   correlation, ridge, lasso, NeighbourNet, signed forest.
Secondary, never decides: genes found whatever the TF, plus and minus signs, 15% and 40% repression, small subtypes
(21 cells per donor), clean data, 100 against 500 trees.

### Result (jobs 337348, 337349, 337379; 76 of 76 tasks finished, 2026-12-28)
Share of the top 30 that truly changes, observed counts, 300 cells per donor, 25% repression, mean of 5 seeds, best k:

| method | k | score | seed SD | depth | AD | noise-free data, same k |
|---|---|---|---|---|---|---|
| correlation | 50 | 0.33 | 0.06 | 0.37 | 0.29 | 0.61 |
| signed forest | 50 | 0.30 | 0.08 | 0.32 | 0.28 | 0.73 |
| ridge | 30 | 0.30 | 0.08 | 0.31 | 0.28 | 0.73 |
| lasso | 50 | 0.28 | 0.05 | 0.29 | 0.27 | 0.95 |
| NeighbourNet | 50 | 0.07 | 0.03 | 0.01 | 0.13 | 0.38 |

By the rules, correlation wins: highest score, false alarms about 5% (rule 2), shuffled 0.00, and it is the simplest. Its lead on ridge and
the forest is small (0.03). Limits:
- Of the links correlation calls at 10% FDR, 62 to 68% truly change (k = 50). Rule 2 only counts genes without any change, so it misses wrong TFs in the right gene.
- Small subtypes (21 cells per donor): every method scores 0.00 to 0.01, the same as shuffled.
- 500 trees score the same as 100. With 15% and 40% repression correlation is also highest (0.33 and 0.29).
- NeighbourNet was run per donor with k set to ours; we did not tune it, so this doesn't show what it can do in its own setup.

### Follow-up: curved effects (rules written before any score was seen, 2026-12-28)
All links in the main test are straight lines on the log scale, which favours correlation and ridge. `simulate_change.py ... SHAPE` repeats it with
effects that level off or switch (`bend`), rise and then fall (`hump`), or a third of each and a third straight (`mix`); same spread, so only the shape differs.
`run_curved.py`, k = 30 and 50, 5 seeds, 300 cells per donor, 25% repression. The forest replaces ridge as main method only if, on observed counts at each method's
best k, its paired lead over ridge in `bend` or `mix` is larger than one standard deviation over seeds, with at most 10% false alarms. `hump` is an extreme case and doesn't decide.
`curves.py` ranks TFs by the unsigned forest score. In the signed score, the rising and falling halves of a hump can cancel, so both are scored here.

### Follow-up 2: a fair chance for the forest (rules written before any score was seen, including those of follow-up 1; 2026-12-28)
Shapes as an experiment in human cells suggests (`real`: 35% straight, 60% bend, 5% hump; Domingo et al., eLife 100555), at 300 and 700 cells per donor.
1. **Tuning on separate simulations** (seeds 10 to 12, `real`, 300 cells, k = 50): TFs tried per split 10, 33 or 100, at least 3, 5 or 10 cells per leaf.
   The best mean score sets the signed forest for everything below. Ridge already sets its own penalty per gene.
2. **Deciding test** (seeds 0 to 4): the main score, averaged over 300 and 700 cells per donor, observed counts, each method at its best k (30 or 50).
   The signed forest replaces ridge if its paired lead is larger than one standard deviation over seeds, with at most 10% false alarms.
3. **Tie-breaker: groups of targets** (`real+group`): all links of 5 TFs change with depth and of 5 others in AD. Score: share of the top 5 TFs that is right.
   Same margin, averaged over 300 and 700 cells. If that is a tie too, ridge, as the simpler one. 21 cells per donor is reported but doesn't decide.
This replaces the rule of follow-up 1, which becomes background: `bend` and `mix` are less realistic than `real`.

### Follow-up 3: harder in the ways real data is (2026-12-28, no score of follow-up 1 or 2 seen yet)
**Error found in our own code:** `lognorm` used the simulation's true sequencing depth, which real data doesn't give. It now uses each cell's total count.
The results above were made with the old version; `change/fixed` repeats the main test with the new one.

A literature check (CS-CORE, Su 2023; Fernandez-de-Retana 2026 preprint; TF activity, TIGER 2024) gave these missing problems, now options of `simulate_change.py`:
`act`, `hidden`, `mix`, `pos`, `weak`, and `full` for all five. Each also runs alone, to see which one hurts which method. `none` has no changes at all.
**The rules of follow-up 2 stay, with `real+full` in place of `real` in tuning, deciding test and tie-breaker.** If no method reaches 5% there, `real` decides.
On `none`, the method that wins may report at most 10% false alarms at p < 0.05, for depth and for AD.
Not covered: about 1,000 TFs instead of 100, TFs that regulate each other, age, sex and post-mortem delay.

### Follow-up 4: 1,000 TFs (written before any score was seen, 2026-12-28)
`TFS=1000` repeats `real+full` with 1,000 TFs in 20 groups that rise together, 300 cells per donor, k = 50, seeds 0 to 4. The forest tries the same share of TFs per split
as in the tuned setting. Reported next to the deciding test. If it points to another method than the deciding test, that goes to Duco instead of being settled by a rule.

### Results so far (2026-12-30)
- **Curved effects** (follow-up 1, job 337683, old normalisation): correlation / ridge / signed forest at best k: straight 0.33 / 0.30 / 0.30, bend 0.28 / 0.24 / 0.25, mix 0.23 / 0.20 / 0.19, hump 0.08 / 0.08 / 0.08.
  The unsigned forest gets 0.02 to 0.05 with noise. On clean humps it gets 0.53 against 0.27 for the signed one: the signs cancel.
- **Main test with total counts** (job 337824): 0.33 / 0.29 / 0.30. The normalisation error hardly mattered.
- **Forest tuning** on `real+full` (job 337824): best are 10 TFs per split with at least 3 or 5 cells per leaf, both 0.239. We keep 5, the setting used so far. Others 0.18 to 0.23.

### Decision (2026-12-30)
**Ridge is the main method; plain kScReNI (the original unsigned random forest) runs alongside**, on the same cells, neighbours and genes. Decided with 24 of 90 runs of the deciding test in.
The test was stopped by choice on the same evening, after 31 of 90 runs (jobs 347327, 347328). So it is incomplete, and the rules above were not applied in full.
The 1,000-TF runs never started, and there is no 700-cell run at k = 50. `real+full`, correlation / ridge / signed forest:

| cells per donor, k | seeds | top 30 links | top 5 TF groups |
|---|---|---|---|
| 300, 30 | 0-2 | 0.23 / 0.19 / 0.18 | 0.27 / 0.40 / 0.27 |
| 300, 50 | 0-2 | 0.28 / 0.20 / 0.22 | 0.23 / 0.27 / 0.27 |
| 700, 30 | 0-1 | 0.38 / 0.37 / 0.33 | 0.45 / 0.50 / 0.25 |

False alarms on `none` (2 seeds): 5 to 6% for all three.

### Seeds
From 2026-12-30 every new random step uses the project's one seed, **20051006** (`src/screni/seed.py`, commit b322f0e on `final-duco-spatial-grn`).
Repeated simulations need different random draws, so simulation i uses `np.random.default_rng([SEED, i])`.
Everything above keeps its own seeds and isn't rerun for this: simulations 0 to 4 (or 0 to 5), signed forest 42, forest baseline 100, PCA, shuffling and tie-breaking 0,
random baseline 1, thesis rerun its published seeds. If the stopped deciding test is ever finished, it keeps simulations 0 to 4, so old and new runs can be combined.

### Bug found in ridge (2026-12-30)
The leave-one-out error capped the leverage at 0.999. With few cells and many TFs the weakest penalties go past that, their error looked too small, and ridge picked too weak a penalty.
Fixed in `change.py`, `run_methods.py` and `cell_specificity.py`; the exact formula matches brute-force leave-one-out (100 and 300 predictors).
- **100 TFs (all results above):** hardly affected. One simulation (`real+full`, 300 cells per donor, seed 0): another penalty in 6% (k = 30) and 0.3% (k = 50) of the cell-gene pairs, score 0.27 to 0.27 and 0.23 to 0.25. Not rerun in full.
- **1,000 TFs:** 66 to 77% of the penalties were wrong. No 1,000-TF result had been made yet.
