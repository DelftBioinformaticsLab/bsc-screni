"""Pooled numbers for the thesis rerun: out-of-bag R2 per condition, and edge variance against ChIP-Atlas precision."""
import sys
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

warnings.filterwarnings("ignore", "Mean of empty")
D = Path(sys.argv[1])
P = Path("/tudelft.net/staff-umbrella/ScReNI/bsc-screni/data")


def read(data, cond, seed, net=False):
    fs = sorted(D.glob(f"{data}_{cond}_s{seed}_*.npz"))
    z = [np.load(f) for f in fs]
    o = np.argsort(np.concatenate([q["cells"] for q in z]))
    return {k: np.concatenate([q[k] for q in z])[o] for k in ["oob", "size", "distinct"] + (["net"] if net else [])}


print("== out-of-bag R2", flush=True)
for data in ("seaad", "retina"):
    for c in ("published", "fixed", "published_null", "fixed_null"):
        if not list(D.glob(f"{data}_{c}_s42_*.npz")):
            continue
        r = read(data, c, 42)
        g = np.nanmean(r["oob"], axis=0)
        g = g[np.isfinite(g)]
        print(f"{data:7s}{c:15s} cells {len(r['oob'])} window {r['size'].mean():.0f} distinct {r['distinct'].mean():.0f} | "
              f"mean over genes {g.mean():.3f} sd {g.std(ddof=1):.3f} negative genes {(g < 0).sum()}/{len(g)}")

if not list(D.glob("retina_published_s4330_*.npz")):
    sys.exit()
genes = np.array(ad.read_h5ad(P.parents[1] / "mgusu/bsc-screni/data/processed/retinal_rna_sub.h5ad").var_names)
keep = set(genes)
ct = pd.concat([c[c["TF"].isin(keep) & c["Target_genes"].isin(keep)] for c in pd.read_csv(    # large file, so in chunks
    P / "paper/reference/mmp9.TSV.5kb_TF_target.df.txt", sep="\t", chunksize=2_000_000)])
assert len(ct) == 5896, len(ct)      # the number in the thesis notebook
ix = {g: i for i, g in enumerate(genes)}
right = np.zeros((len(genes),) * 2, bool)       # rows regulators, columns targets, as in the weight matrix
right[ct["TF"].map(ix), ct["Target_genes"].map(ix)] = True
print(f"== ChIP-Atlas: {right.sum()} pairs, {right.any(1).sum()} TFs; share of all pairs {right.mean():.4f}; "
      f"among TF rows {right[right.any(1)].mean():.4f}")
seeds = [892, 7739, 6545, 4388, 4330]
nets = np.stack([read("retina", "published", s, True)["net"] for s in seeds])
oob = np.nanmean(read("retina", "published", 42)["oob"], axis=1)
var = nets.var(0).mean((1, 2))
w = nets[0]
dens = (w > 0).sum((1, 2))
tf = right.any(1)


def pr(W, T, k):
    p, r = [], []
    for m in W.reshape(len(W), -1):
        n = int((m > 0).sum()) if k == 0 else k
        top = np.argpartition(-m, n - 1)[:n]
        h = T.ravel()[top].sum()
        p.append(h / n); r.append(h / T.sum())
    return np.array(p), np.array(r)


def partial(a, b, c):
    a, b, c = map(rankdata, (a, b, c))
    f = lambda y: y - np.polyval(np.polyfit(c, y, 1), c)  # noqa: E731
    return np.corrcoef(f(a), f(b))[0, 1]


print(f"edges > 0 per cell: median {np.median(dens):.0f} of {w[0].size}; spearman(variance, density) {spearmanr(var, dens)[0]:.2f}")
for nm, W, T in (("thesis direction (transposed)", w, right.T), ("correct direction", w, right), ("correct, TF rows only", w[:, tf], right[tf])):
    for k in (0, 500, 1000, 2000):
        p, r = pr(W, T, k)
        print(f"{nm:31s} top {'all>0' if k == 0 else k:>5} precision {p.mean():.4f} = {p.mean() / T.mean():.2f}x random, recall {r.mean():.3f} | "
              f"rho(variance, precision) {spearmanr(var, p)[0]:+.2f}, given density {partial(var, p, dens):+.2f} | "
              f"rho(OOB, precision) {spearmanr(oob, p)[0]:+.2f} | rho(density, recall) {spearmanr(dens, r)[0]:+.2f}")
top = [np.argpartition(-n.reshape(len(w), -1), 499, axis=1)[:, :500] for n in nets[:2]]
print("top-500 edges shared between two seeds:", round(float(np.mean([len(np.intersect1d(a, b)) / 500 for a, b in zip(*top)])), 3))
