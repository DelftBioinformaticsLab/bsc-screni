"""Rerun of the ScReNI stability thesis (Cimpean 2026) with its own infer_wscreni.py, unchanged.

Conditions (cells in each window):
  published  as run: the cell + its stored neighbour list. The SEA-AD list contains the cell itself, so it is in twice.
  fixed      the cell once + its neighbours
  *_null     same window, every gene and peak shuffled over the distinct cells: nothing to learn
Shards write out-of-bag R2 (and networks for retina); summarise.py pools them. No cell or donor output is printed.
"""
import argparse
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from joblib import Parallel, delayed

P = Path("/tudelft.net/staff-umbrella/ScReNI/bsc-screni/data/processed")
RETINA = Path("/tudelft.net/staff-umbrella/ScReNI/mgusu/bsc-screni/data/processed")


def load(name):
    if name == "seaad":
        rna, base = ad.read_h5ad(P / "seaad/seaad_paired_rna_sub42.h5ad"), str(P / "seaad/seaad_paired_sub42")
        knn = np.asarray(rna.uns["knn_indices"])
    else:
        # the shared file was replaced on 2026-06-19 by a 1,709-gene version; this copy still has the thesis' 500 genes
        rna, base = ad.read_h5ad(RETINA / "retinal_rna_sub.h5ad"), str(RETINA / "retinal")
        assert rna.n_vars == 500
        knn = np.load(base + "_knn_indices.npy")
    x = (rna.X.toarray() if sp.issparse(rna.X) else np.asarray(rna.X)).T.astype(float)
    peaks = pd.unique(pd.read_csv(base + "_triplets.csv")["peak"])
    pm = np.load(base + "_peak_overlap_matrix.npz", allow_pickle=True)["peak_matrix"].T.astype(float)
    assert pm.shape == (len(peaks), x.shape[1]), (pm.shape, len(peaks), x.shape)
    rows = []
    for _, r in pd.read_csv(base + "_gene_labels.csv").iterrows():
        if pd.isna(r["associated_peaks"]):
            continue
        tf = ";".join(str(r["associated_TFs"]).split(",")) if pd.notna(r["associated_TFs"]) else ""
        rows += [(r["gene"], q.strip(), tf, r["type"]) for q in str(r["associated_peaks"]).split(",")]
    return x, pm, list(rna.var_names), list(peaks), knn, list(zip(*rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["seaad", "retina"], required=True)
    ap.add_argument("--cond", choices=["published", "fixed", "published_null", "fixed_null"], required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--shards", type=int, required=True)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--ext", type=Path, required=True, help="folder with the thesis' infer_wscreni.py")
    ap.add_argument("--networks", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(a.ext))
    from infer_wscreni import GenePeakOverlapLabs, gene_peak_random_forest
    x, pm, genes, peaks, knn, lab = load(a.data)
    labs = GenePeakOverlapLabs(*lab)

    def one(i):
        idx = np.r_[i, knn[i]]
        if a.cond.startswith("fixed"):
            idx = np.r_[i, knn[i][knn[i] != i]]
        X, Y = x[:, idx].copy(), pm[:, idx].copy()
        if a.cond.endswith("null"):
            u, inv = np.unique(idx, return_inverse=True)
            r = np.random.default_rng([a.seed, i])
            X, Y = (r.permuted(m[:, u], axis=1)[:, inv] for m in (x, pm))
        w, oob = gene_peak_random_forest(pd.DataFrame(X, index=genes), pd.DataFrame(Y, index=peaks), labs, n_jobs=1, seed=a.seed)
        return oob, (w.astype(np.float32) if a.networks else None), len(idx), len(np.unique(idx))
    cells = np.arange(a.shard, x.shape[1], a.shards)
    r = Parallel(a.jobs)(delayed(one)(i) for i in cells)
    a.out.mkdir(parents=True, exist_ok=True)
    f = a.out / f"{a.data}_{a.cond}_s{a.seed}_{a.shard}.npz"
    np.savez(f, cells=cells, oob=np.stack([q[0] for q in r]), size=[q[2] for q in r], distinct=[q[3] for q in r],
             **({"net": np.stack([q[1] for q in r])} if a.networks else {}))
    print("wrote", len(cells), "cells")


if __name__ == "__main__":
    main()
