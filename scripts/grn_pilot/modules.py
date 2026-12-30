"""TF modules with the connection specificity index (CSI), for any table of TFs x something (network weights, or regulon scores per nucleus).
python modules.py NET FIT OUT SUBCLASS   Reads the donors' networks that are there, so it can run as soon as a cell type is ready, and again when donors are added.
1. Stability: random groups of donors without overlap. mean: average of the networks per nucleus; whole: one network per donor from all its nuclei, a diagnosis of the neighbour step.
2. Modules from all donors. Depth and diagnosis aren't read. Writes pooled tables only."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score, silhouette_score

SEED, MARGIN, SPLITS, KS = 20051006, .05, 10, range(2, 21)


def rows(M):
    M = M - M.mean(1, keepdims=True); n = np.linalg.norm(M, axis=1, keepdims=True); return np.divide(M, n, out=np.zeros_like(M), where=n > 1e-12)


def csi(M):
    """CSI of two TFs: the share of TFs that resemble neither of them as much as they resemble each other (correlation at least MARGIN lower)."""
    R = rows(M.astype("f8")); R = R @ R.T; n = len(R); C = np.empty((n, n))
    for i in range(n): C[i] = ((R[i][None] < R[i][:, None] - MARGIN) & (R < R[i][:, None] - MARGIN)).sum(1) / n
    np.fill_diagonal(C, 1); return (C + C.T) / 2


def tree(C): return linkage(squareform(1 - C, checks=False), "average")


def modules(C, k=None):
    """Hierarchical clustering on 1 - CSI. The number of modules has the best silhouette, unless it is given."""
    t = tree(C)
    if k is None: k = max(KS, key=lambda k: silhouette_score(1 - C, fcluster(t, k, "maxclust"), metric="precomputed") if len(set(fcluster(t, k, "maxclust"))) > 1 else -1)
    return fcluster(t, k, "maxclust"), k


def compare(A, B, k, m=50):
    """Own: a TF's strongest targets in common. Found: share of TFs whose most similar TF in the other group is itself."""
    a, b = (np.argsort(-np.abs(X), 1)[:, :m] for X in (A, B)); r = rows(A) @ rows(B).T; ca, cb = csi(A), csi(B); u = np.triu_indices(len(ca), 1)
    return dict(own=np.mean([len(np.intersect1d(x, y)) / m for x, y in zip(a, b)]), profile_r=np.diag(r).mean(), other_r=(r.sum() - np.trace(r)) / (r.size - len(r)), found=(r.argmax(1) == np.arange(len(r))).mean(), csi_r=np.corrcoef(ca[u], cb[u])[0, 1], module_ari=adjusted_rand_score(modules(ca, k)[0], modules(cb, k)[0]))


def main():
    net, fit, out, q = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]); out.mkdir(parents=True, exist_ok=True); f = fit / f"fit{q}.npz"
    if not f.exists() or not list(net.glob(f"mean_{q}_*.npy")): return print("skipped: no networks")
    f = np.load(f); T = f["genes"][f["tf"]]; g = np.random.default_rng(SEED); res = []
    for kind in ("mean", "whole"):
        X = [np.load(p).astype("f4") for p in sorted(net.glob(f"{kind}_{q}_*.npy"))]; D = len(X); C = csi(sum(X) / D); lab, k = modules(C); n = np.bincount(lab)[1:]
        pd.DataFrame(dict(tf=T, module=lab)).to_csv(out / f"modules_{kind}_{q}.csv", index=False)
        for m in sorted({1, 3, 6, D // 2}):
            if 2 * m <= D and m > 0:
                for _ in range(SPLITS): p = g.permutation(D); res.append(dict(number=q, networks=kind, donors=D, per_group=m, half=m == D // 2, chance=50 / X[0].shape[1], modules=k, largest=n.max() / n.sum(), **compare(sum(X[i] for i in p[:m]) / m, sum(X[i] for i in p[m:2 * m]) / m, k)))
    if res: pd.DataFrame(res).groupby(["number", "networks", "donors", "per_group", "half"]).mean().reset_index().to_csv(out / f"stability_{q}.csv", index=False)
    print("done")


if __name__ == "__main__":
    main()
