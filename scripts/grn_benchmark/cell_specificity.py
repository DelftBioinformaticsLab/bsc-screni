"""Are the per-cell networks really cell specific? Added after the first scores were seen (2026-12-25), so exploratory.

own      AUPRC ratio of each cell's network against its own truth
swapped  the same networks against the truth of a random other cell; own > swapped means cell-specific signal
mean     the average of all per-cell networks, used for every cell
similar  mean Spearman correlation between the networks of two cells (1 = same network everywhere)
ridge_to_global: per-cell ridge on what the global ridge leaves unexplained, added to the global weights.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import rankdata

from common import load, lognorm, neighbours, score
from run_methods import corr, ridge

sim, counts, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
x, reg, cells, truth = load(sim, counts)
z = lognorm(x)
z = (z - z.mean(0)) / (z.std(0) + 1e-9)
other = np.empty(len(cells), int); r = np.random.default_rng(0).permutation(len(cells)); other[r] = np.roll(r, 1)
rows = []


def add(name, k, w):
    f = w.reshape(len(w), -1)[:, np.any(w.reshape(len(w), -1) != 0, 0)]
    q = np.stack([rankdata(np.abs(v)) for v in f[:60]])
    c = np.corrcoef(q)[np.triu_indices(len(q), 1)]
    own = score(w, truth, reg)
    m = np.broadcast_to(np.abs(w).mean(0), w.shape)
    rows.append(dict(sim=sim.name, counts=counts, method=name, k=k, own=own["auprc_ratio"], swapped=score(w, truth[other], reg)["auprc_ratio"],
                     mean=score(m, truth, reg)["auprc_ratio"], similar=float(np.nanmean(c)), follows_change=own["follows_change"]))
    print(rows[-1], flush=True)


add("truth_itself", 0, truth)
g, _ = ridge(z, reg)
add("global_ridge", 0, np.broadcast_to(g, truth.shape).copy())
left = z - z[:, reg] @ g


def local(i, idx):
    """Residual ridge: regulators predict what the global model leaves; scaled as the global model."""
    X = z[idx][:, reg] - z[idx][:, reg].mean(0)
    Y = left[idx] - left[idx].mean(0)
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    UY = U.T @ Y
    best, B = (Y**2).sum(0) * (len(idx) / (len(idx) - 1)) ** 2, np.zeros_like(g)    # no local change unless it predicts better
    for a in np.logspace(0, 4, 9):
        f = s**2 / (s**2 + a)
        h = np.minimum(U**2 @ f + 1 / len(idx), 1 - 1e-9)
        e = (((Y - U @ (f[:, None] * UY)) / (1 - h)[:, None]) ** 2).sum(0)
        b = e < best
        best[b] = e[b]
        B[:, b] = Vt.T @ ((s / (s**2 + a))[:, None] * UY[:, b])
    B[np.arange(len(reg)), reg] = 0
    return g + B


for k in (20, 50, 100, 200, 400):
    nn = neighbours(x, cells, k)
    with Parallel(8) as p:
        add("ridge_to_global", k, np.stack(p(delayed(local)(i, nn[i]) for i in range(len(cells)))))
        if k >= 100:
            add("knn_ridge", k, np.stack(p(delayed(lambda i: ridge(z[nn[i]], reg)[0])(i) for i in range(len(cells)))))
            add("knn_pearson", k, np.stack(p(delayed(lambda i: corr(z[nn[i]], reg))(i) for i in range(len(cells)))))
    f = Path("nnet") / f"{sim.name}_{counts}_{k}.bin"
    if f.exists():
        add("neighbournet", k, np.fromfile(f, np.float32).reshape(len(cells), x.shape[1], len(reg)).transpose(0, 2, 1))
out.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(out / f"{sim.name}_{counts}.csv", index=False)
