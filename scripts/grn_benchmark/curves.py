"""How often is the real TF ranked first of 20, for differently shaped effects? Invented data; the TF explains 40% of the gene."""
import numpy as np

from run_methods import corr, ridge
from signed_forest import _forest

F = {"straight line": lambda a: a, "levels off": lambda a: 1 / (1 + np.exp(-2 * a - 2)), "switch (threshold)": lambda a: (a > .5) * 1., "rises, then falls": lambda a: -a**2,
     "two TFs needed together": None}
for n in (51, 201):
    for name, f in F.items():
        h = np.zeros(3); N = 300
        for s in range(N):
            g = np.random.default_rng(s); X = g.normal(size=(n, 20)); y = ((X[:, 0] > 0) & (X[:, 1] > 0)) * 1. if f is None else f(X[:, 0])
            y = (y - y.mean()) / y.std() + g.normal(size=n) * np.sqrt(1.5); Z = np.c_[X, y]; reg = np.arange(20); ok = 2 if f is None else 1
            S, U = np.zeros(20), np.zeros(20); _forest(np.ascontiguousarray(X.T), y, -1, 200, 4, 5, 99, 1, s, S, U)
            for i, w in enumerate((corr(Z, reg)[:, 20], ridge(Z, reg)[0][:, 20], U)):
                h[i] += len(set(np.argsort(-np.abs(w))[:ok]) & set(range(ok))) / ok
        print(n, f"{name:26s} pearson/ridge/forest", np.round(100 * h / N))
