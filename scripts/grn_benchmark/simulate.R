# scMultiSim data with a known network per cell.
# Rscript simulate.R <seed> <design: small|wide> <out_dir> [cells] [scored cells]
# small: scMultiSim's GRN_params_100 (6 regulators); wide: 50 regulators, 300 targets, 1-4 regulators each.
suppressPackageStartupMessages(library(scMultiSim))
a <- commandArgs(trailingOnly = TRUE)
seed <- as.integer(a[1]); design <- a[2]; out <- a[3]
n <- if (length(a) > 3) as.integer(a[4]) else 2000L
n_score <- if (length(a) > 4) as.integer(a[5]) else 200L
dir.create(out, recursive = TRUE, showWarnings = FALSE)
set.seed(seed)
if (design == "small") {
  data(GRN_params_100); grn <- GRN_params_100; changing <- 20
} else {
  grn <- do.call(rbind, lapply(51:350, function(g) {
    r <- sample(1:50, sample(1:4, 1))
    data.frame(regulated.gene = g, regulator.gene = r, regulator.effect = runif(length(r), 1, 5))
  }))
  changing <- 100
}
res <- sim_true_counts(list(
  rand.seed = seed, GRN = grn, num.cells = n, num.cifs = 500, tree = Phyla1(),
  diff.cif.fraction = 0.8, do.velocity = FALSE, intrinsic.noise = 0.5,
  dynamic.GRN = list(num.steps = 10, cell.per.step = 100, num.changing.edges = changing,
                     create.tf.edges = TRUE, weight.mean = 0, weight.sd = 4)))
add_expr_noise(res, protocol = "UMI", alpha_mean = 0.1, alpha_sd = 0.02, depth_mean = 1e5, depth_sd = 3000)
obs <- res$counts_obs
if (is.list(obs)) obs <- obs[[1]]
stopifnot(identical(dim(obs), dim(res$counts)))
w <- function(x, f, ...) write.table(x, file.path(out, f), sep = "\t", quote = FALSE, ...)
w(res$counts, "true.tsv", row.names = FALSE, col.names = FALSE)
w(as.matrix(obs), "observed.tsv", row.names = FALSE, col.names = FALSE)
cells <- round(seq(1, n, length.out = n_score))
g <- res$cell_specific_grn
regs <- as.integer(colnames(g[[1]])); stopifnot(!anyNA(regs), nrow(g[[1]]) == nrow(res$counts))
w(regs, "regulators.tsv", row.names = FALSE, col.names = FALSE)
w(cells, "scored_cells.tsv", row.names = FALSE, col.names = FALSE)
e <- do.call(rbind, lapply(cells, function(i) {
  nz <- which(g[[i]] != 0, arr.ind = TRUE)
  data.frame(cell = i, target = nz[, 1], regulator = regs[nz[, 2]], weight = g[[i]][nz])
}))
w(e, "edges.tsv", row.names = FALSE)
cat(design, seed, "genes", nrow(res$counts), "regulators", length(regs), "edges per cell", nrow(e) / n_score,
    "| zeros true", mean(res$counts == 0), "observed", mean(obs == 0),
    "| counts per cell observed", median(colSums(obs)), "\n")
