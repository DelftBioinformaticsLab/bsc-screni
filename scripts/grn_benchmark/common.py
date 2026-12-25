"""Loading, neighbours and scoring shared by the benchmark."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score
from sklearn.neighbors import NearestNeighbors


def load(sim: Path, counts: str):
    x = pd.read_csv(sim / f"{counts}.tsv", sep="\t", header=None).to_numpy(float).T  # cells x genes
    reg = np.loadtxt(sim / "regulators.tsv", dtype=int, ndmin=1) - 1
    cells = np.loadtxt(sim / "scored_cells.tsv", dtype=int) - 1
    e = pd.read_csv(sim / "edges.tsv", sep="\t")
    pos = {c: i for i, c in enumerate(cells)}
    rp = {g: i for i, g in enumerate(reg)}
    truth = np.zeros((len(cells), len(reg), x.shape[1]))
    truth[e["cell"].sub(1).map(pos), e["regulator"].sub(1).map(rp), e["target"] - 1] = e["weight"]
    return x, reg, cells, truth


def lognorm(x):
    s = x.sum(1, keepdims=True)
    return np.log1p(x / np.maximum(s, 1) * np.median(s))


def neighbours(x, cells, k, pcs=30):
    """k cells per scored cell, the cell itself first and only once."""
    z = lognorm(x)
    z = (z - z.mean(0)) / (z.std(0) + 1e-9)
    p = PCA(min(pcs, x.shape[1] - 1), random_state=0).fit_transform(z)
    idx = NearestNeighbors(n_neighbors=k).fit(p).kneighbors(p[cells], return_distance=False)
    out = np.empty_like(idx)
    for i, c in enumerate(cells):
        out[i] = np.r_[c, idx[i][idx[i] != c][: k - 1]]
    return out


def score(w, truth, reg):
    """w, truth: cells x regulators x targets. Self pairs are left out."""
    keep = np.ones(truth.shape[1:], bool)
    keep[np.arange(len(reg)), reg] = False
    W, T = w[:, keep], truth[:, keep]
    A, Y = np.nan_to_num(np.abs(W)), T != 0
    ap, ep = [], []
    for a, y in zip(A, Y):
        if y.sum() == 0:
            continue
        # break ties at random, so constant weights score as random
        r = np.lexsort((np.random.default_rng(0).random(len(a)), a))[::-1]
        s = np.empty(len(a)); s[r] = np.arange(len(a), 0, -1)
        ap.append(average_precision_score(y, s) / y.mean())
        ep.append(y[r[: y.sum()]].mean() / y.mean())
    # does the weight follow the true effect over cells, for edges that change?
    ch = (np.abs(T).std(0) > 0) & ((T != 0).mean(0) > 0.05) & ((T != 0).mean(0) < 0.95)
    follow = np.nan
    if ch.any() and A[:, ch].std(0).max() > 0:
        ra, rt = rankdata(A[:, ch], axis=0), rankdata(np.abs(T[:, ch]), axis=0)
        ra -= ra.mean(0); rt -= rt.mean(0)
        d = np.sqrt((ra**2).sum(0) * (rt**2).sum(0))
        follow = float(np.mean(np.divide((ra * rt).sum(0), d, out=np.zeros_like(d), where=d > 0)))
    return dict(auprc_ratio=float(np.mean(ap)), epr=float(np.mean(ep)), follows_change=follow, changing_edges=int(ch.sum()))
