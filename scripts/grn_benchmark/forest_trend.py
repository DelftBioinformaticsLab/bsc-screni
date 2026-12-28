"""Do per-cell links that change along a gradient show up? Invented data, true neighbours, one donor: a best case.
50 TFs, 40 genes, 5 TFs per gene (half repress), TFs explain 10% of a gene; for half the genes the links grow from 0 to 2x. python forest_trend.py N K [SEED]"""
import sys
import time

import numpy as np
from sklearn.metrics import roc_auc_score

from run_methods import corr, ridge
from signed_forest import signed_forest

n, k = int(sys.argv[1]), int(sys.argv[2])
seeds = [int(sys.argv[3])] if len(sys.argv) > 3 else range(6)
res = {}
for s in seeds:
    g = np.random.default_rng(s); G = 40; reg = np.arange(50)
    d = np.sort(g.random(n)); X = g.normal(size=(n, 50)); B = np.zeros((50, G))
    for t in range(G):
        B[g.choice(50, 5, False), t] = g.permutation([-1, -1, 1, 1, g.choice([-1, 1])]) / np.sqrt(5)
    ch = np.arange(G) < G // 2
    Y = (X @ B) * np.where(ch, 2 * d[:, None], 1.0); Y = Y + g.normal(size=Y.shape) * Y.std(0) * 3
    Z = np.c_[X, Y]; cells = np.arange(0, n, max(1, n // 250))
    nn = np.stack([np.arange(a, a + k + 1) for a in np.clip(cells - k // 2, 0, n - k - 1)])
    F, U = signed_forest(Z, nn, reg, 500, 7, 1, 99, 0, s); F5, _ = signed_forest(Z, nn, reg, 500, 7, 5, 99, 0, s)
    W = {"forest unsigned": U, "forest signed": F, "forest signed leaf5": F5, "pearson": np.stack([corr(Z[i], reg) for i in nn]), "ridge": np.stack([ridge(Z[i], reg)[0] for i in nn])}
    dc = d[cells] - d[cells].mean(); L = B != 0; y = np.broadcast_to(ch, B.shape)[L]
    for m, w in W.items():
        w = w[:, :, 50:]; sg = np.ones_like(B) if m == "forest unsigned" else np.sign(B)
        one = np.mean([roc_auc_score(L.ravel(), np.abs(a).ravel()) for a in w[::25]]); av = w.mean(0)
        sign = np.nan if m == "forest unsigned" else (np.sign(av[L]) == np.sign(B[L])).mean()
        res.setdefault(m, []).append([one, roc_auc_score(L.ravel(), np.abs(av).ravel()), roc_auc_score(y, (np.tensordot(dc, w, 1) * sg)[L]), sign])
for m, r in res.items():
    print(n, k, f"{m:22s} one cell {np.mean(r,0)[0]:.2f} | averaged {np.mean(r,0)[1]:.2f} | changing vs constant {np.mean(r,0)[2]:.2f} | sign right after averaging {np.mean(r,0)[3]:.2f}")
