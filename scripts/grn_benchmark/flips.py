"""Which links flip sign in a 'disease' group, when TFs rise together? Invented data, neighbours from the same group, no donors: a best case.
60 TFs in groups of 6 that share a correlation R, 100 genes with 4 TFs each (together 30% of the gene); in 10 genes one link flips in disease.
Score: of the 10 links with the largest change in average weight, how many truly flipped; and how many are a neighbour TF of the flipped one. python flips.py R SEED"""
import sys

import numpy as np

from run_methods import corr, ridge
from signed_forest import signed_forest

R, s = float(sys.argv[1]), int(sys.argv[2]); g = np.random.default_rng(s); P, G, n, k = 60, 100, 1500, 50; reg = np.arange(P); grp = reg // 6
B = np.zeros((P, G))
for t in range(G):
    B[[g.choice(np.flatnonzero(grp == h)) for h in g.choice(10, 4, False)], t] = g.choice([-1, 1], 4) / 2
D = B.copy(); flipped = np.zeros_like(B, bool)
for t in range(10):
    i = g.choice(np.flatnonzero(B[:, t])); D[i, t] *= -1; flipped[i, t] = True
M = {}
for b in (B, D):
    X = np.sqrt(R) * g.normal(size=(n, 10))[:, grp] + np.sqrt(1 - R) * g.normal(size=(n, P)); Z = np.c_[X, X @ b + g.normal(size=(n, G)) * np.sqrt(7 / 3)]
    nn = np.stack([np.arange(a, a + k + 1) for a in np.linspace(0, n - k - 1, 150).astype(int)])
    F, _ = signed_forest(Z, nn, reg, 100, 7, 5, 99, 0, s)
    for m, w in {"correlation": np.mean([corr(Z[i], reg) for i in nn], 0), "ridge": np.mean([ridge(Z[i], reg)[0] for i in nn], 0), "signed forest": F.mean(0)}.items():
        M.setdefault(m, []).append(w[:, P:])
for m, (a, b) in M.items():
    top = np.argsort(-np.abs(b - a), axis=None)[:10]; i, t = np.unravel_index(top, a.shape); hit = flipped[i, t]
    near = np.array([not h and flipped[grp == grp[x], y].any() for h, x, y in zip(hit, i, t)])
    print(R, s, m, hit.mean(), near.mean(), sep=",")
