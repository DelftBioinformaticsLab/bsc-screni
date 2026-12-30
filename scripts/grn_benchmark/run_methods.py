"""One simulation x count type x k (k = 0: the global methods). Appends rows to a CSV."""
import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor

from common import load, lognorm, neighbours, score

warnings.filterwarnings("ignore")
ALPHAS = np.logspace(-1, 4, 11)


def corr(x, reg):
    z = x - x.mean(0)
    s = np.sqrt((z**2).sum(0))
    return np.divide(z[:, reg].T @ z, np.outer(s[reg], s), out=np.zeros((len(reg), x.shape[1])), where=np.outer(s[reg], s) > 1e-12)


def ridge(x, reg):
    """Ridge of every gene on the regulators; one penalty per target by leave-one-out CV (closed form).
    A regulator is never its own predictor. Returns regulators x genes and the LOO R2 per gene."""
    n, g = x.shape
    z = x - x.mean(0)
    sd = z.std(0)
    z = np.divide(z, sd, out=np.zeros_like(z), where=sd > 1e-12)
    W, r2 = np.zeros((len(reg), g)), np.full(g, np.nan)

    def solve(X, Y):
        U, s, Vt = np.linalg.svd(X, full_matrices=False)
        UY = U.T @ Y
        best = np.full(Y.shape[1], np.inf)
        B = np.zeros((X.shape[1], Y.shape[1]))
        for a in ALPHAS:
            f = s**2 / (s**2 + a)
            h = (U**2 @ f) + 1 / n
            err = (((Y - U @ (f[:, None] * UY)) / (1 - np.minimum(h, 1 - 1e-9))[:, None]) ** 2).sum(0)
            m = err < best
            best[m] = err[m]
            B[:, m] = Vt.T @ ((s / (s**2 + a))[:, None] * UY[:, m])
        return B, best
    tg = np.setdiff1d(np.arange(g), reg)
    B, e = solve(z[:, reg], z[:, tg])
    W[:, tg] = B
    r2[tg] = 1 - e / n
    for i, r in enumerate(reg):
        o = np.delete(np.arange(len(reg)), i)
        B, e = solve(z[:, reg[o]], z[:, [r]])
        W[o, r] = B[:, 0]
        r2[r] = 1 - e[0] / n
    r2[sd <= 1e-12] = np.nan
    return W, r2


def forest(x, reg, tf_only, trees=100, seed=100):
    g = x.shape[1]
    W = np.zeros((len(reg), g))
    pred = reg if tf_only else np.arange(g)
    for t in range(g):
        y = x[:, t]
        if y.std() == 0:
            continue
        p = pred[pred != t]
        im = RandomForestRegressor(trees, max_features="sqrt", random_state=seed).fit(x[:, p], y).feature_importances_
        full = np.zeros(g); full[p] = im
        W[:, t] = full[reg]
    return W


def boost_one(x, reg, t):
    """GRNBoost2 settings (arboreto SGBM_KWARGS and early stopping window 25)."""
    p = reg[reg != t]
    m = GradientBoostingRegressor(learning_rate=0.01, n_estimators=5000, max_features=0.1, subsample=0.9, random_state=0)

    def stop(i, est, loc):
        return i >= 24 and est.oob_improvement_[i - 24: i + 1].mean() < 0
    m.fit(x[:, p], x[:, t], monitor=stop)
    out = np.zeros(x.shape[1]); out[p] = m.feature_importances_ * m.n_estimators_
    return out[reg]


def aucell(x, sets, frac=0.05):
    """Recovery-curve area in the top ``frac`` of each cell's ranking (at least 20 genes)."""
    n, g = x.shape
    top = max(20, int(np.ceil(frac * g)))
    noise = np.random.default_rng(0).random((n, g)) * 1e-6
    rk = rankdata(-(x + noise), axis=1)
    out = np.zeros((n, len(sets)))
    for i, s in enumerate(sets):
        r = rk[:, s]
        hit = np.where(r <= top, top - r + 1, 0).sum(1)
        m = min(len(s), top)
        out[:, i] = hit / (m * top - m * (m - 1) / 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", type=Path, required=True)
    ap.add_argument("--counts", choices=["true", "observed"], required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--rf-cells", type=int, default=200, help="score the all-gene forest on this many cells")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    x, reg, cells, truth = load(a.sim, a.counts)
    z = lognorm(x)
    rows = []

    def add(name, w, sec, tr=truth, **kw):
        if w.ndim == 2:
            w = np.broadcast_to(w, tr.shape)
        rows.append(dict(sim=a.sim.name, counts=a.counts, k=a.k, method=name, cells=len(tr), cpu_s_per_cell=sec / len(tr), **score(w, tr, reg), **kw))
        print(rows[-1], flush=True)
    with Parallel(a.jobs) as pool:
        def per_cell(f, c):
            t = time.time()
            r = pool(delayed(f)(i) for i in c)
            return r, (time.time() - t) * a.jobs
        if a.k == 0:
            add("random", np.random.default_rng(1).random(truth.shape), 0)
            t = time.time(); c = corr(z, reg); add("global_pearson", c, time.time() - t)
            t = time.time(); w, _ = ridge(z, reg); add("global_ridge", w, time.time() - t)
            t = time.time()
            n = len(z)
            add("lioness_pearson", np.stack([n * c - (n - 1) * corr(np.delete(z, i, 0), reg) for i in cells]), time.time() - t)
            tg = range(x.shape[1])

            def g3(t):
                p = reg[reg != t]
                f = np.zeros(x.shape[1])
                f[p] = RandomForestRegressor(500, max_features="sqrt", random_state=0).fit(z[:, p], z[:, t] / (z[:, t].std() + 1e-12)).feature_importances_
                return f[reg]
            t = time.time(); w = np.stack(pool(delayed(g3)(t) for t in tg), 1); add("global_genie3", w, (time.time() - t) * a.jobs)
            t = time.time(); w = np.stack(pool(delayed(boost_one)(z, reg, t) for t in tg), 1); s = (time.time() - t) * a.jobs
            add("global_grnboost2", w, s)
            m = min(50, max(5, x.shape[1] // 10))
            act = aucell(z, [np.argsort(-w[i])[:m] for i in range(len(reg))])[cells]
            add("scenic_nomotif", w[None] * act[:, :, None], s)
        else:
            nn = neighbours(x, cells, a.k)
            r, s = per_cell(lambda i: corr(z[nn[i]], reg), range(len(cells))); add("knn_pearson", np.stack(r), s)
            r, s = per_cell(lambda i: corr(rankdata(z[nn[i]], axis=0), reg), range(len(cells))); add("knn_spearman", np.stack(r), s)
            r, s = per_cell(lambda i: ridge(z[nn[i]], reg), range(len(cells)))
            add("knn_ridge", np.stack([q[0] for q in r]), s, r2=float(np.nanmean([q[1] for q in r])))
            sub = np.unique(np.linspace(0, len(cells) - 1, min(a.rf_cells, len(cells))).astype(int))
            r, s = per_cell(lambda i: forest(z[nn[i]], reg, True), sub); add("kscreni_rf_tf", np.stack(r), s, truth[sub])
            r, s = per_cell(lambda i: forest(x[nn[i]], reg, False), sub); add("kscreni_rf", np.stack(r), s, truth[sub])
    a.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out / f"{a.sim.name}_{a.counts}_k{a.k}.csv", index=False)


if __name__ == "__main__":
    main()
