# NeighbourNet per donor on normalised data. Rscript nnet_change.R <prefix> <k>
suppressPackageStartupMessages({library(Seurat); library(NeighbourNet)})
a <- commandArgs(trailingOnly = TRUE); s <- scan(paste0(a[1], ".dim"), quiet = TRUE); n <- s[1]; g <- s[2]; P <- s[3]; Tn <- s[4]
z <- matrix(readBin(paste0(a[1], ".z"), "numeric", n * g, size = 4), g, n); donor <- readBin(paste0(a[1], ".donor"), "integer", n, size = 4)
dimnames(z) <- list(paste0("g", 1:g), paste0("c", 1:n)); p <- paste0("g", 1:P); r <- paste0("g", P + 1:Tn); w <- array(0, c(Tn, P, n))
for (d in unique(donor)) {
  i <- which(donor == d); x <- z[, i]; x <- x[apply(x, 1, sd) > 0, ]; pp <- intersect(p, rownames(x)); rr <- intersect(r, rownames(x)); k <- min(as.integer(a[2]), length(i) - 1)
  m <- as(x, "dgCMatrix"); o <- CreateSeuratObject(m); o <- SetAssayData(o, layer = "data", new.data = m)
  o <- prepare.seurat(o, genes = rownames(x), npcs = min(100, length(i) - 1)); o <- prepare.graph(o, knn = k)
  o <- prepare.reg(o, responses = rr, predictors = pp, cells = seq_along(i)); o <- run.nn.reg(o, responses = rr, predictors = pp, k = k)
  e <- Misc(o, "NNet.mod")$effect; w[match(dimnames(e)[[1]], r), match(pp, p), i] <- e[, pp, , drop = FALSE]
}
con <- file(paste0(a[1], ".w"), "wb"); writeBin(as.numeric(w), con, size = 4); close(con)
