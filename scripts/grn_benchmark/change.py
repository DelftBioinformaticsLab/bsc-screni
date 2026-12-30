"""Neighbours within a donor, ridge and lasso for the target genes, and the score for changing links."""
import os

import numpy as np
from scipy.stats import t as tdist
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

try:
    from numba import njit, prange
except ImportError:  # the NeighbourNet environment has no numba, and doesn't need the lasso
    prange, njit = range, lambda **_: lambda f: f

P, G = int(os.environ.get("TFS", 100)), 300  # TFS=1000 for the wide simulations
AL = np.logspace(-1, 4, 11)


def lognorm(o):
    """Corrects for sequencing depth with each cell's total count, as in real data. (Until 2026-12-28 this used the simulation's true value.)"""
    c = o["counts"]; t = c.sum(1); return np.log1p(c / (t / t.mean())[:, None])


def neighbours(z, donor, k, pcs=20):
    """The cell itself and its k most similar cells of the same donor (fewer if the donor is smaller)."""
    v = (z - z.mean(0)) / (z.std(0) + 1e-9); p = PCA(pcs, random_state=0, svd_solver="randomized").fit_transform(v)
    k = min(k, np.bincount(donor).min() - 1); out = np.zeros((len(z), k + 1), int)
    for d in np.unique(donor):
        c = np.flatnonzero(donor == d); i = c[NearestNeighbors(n_neighbors=k + 1).fit(p[c]).kneighbors(p[c], return_distance=False)]
        for a, r in zip(c, i):
            out[a] = np.r_[a, r[r != a][:k]]
    return out


def shuffle(z, donor, depth, seed=0):
    """Give each cell the TF levels of another cell of its donor at a similar depth: levels and trends stay, regulation is gone."""
    g = np.random.default_rng(seed); z = z.copy(); b = np.minimum((depth * 10).astype(int), 9); x = z[:, :P].copy()
    for q in np.unique(donor * 10 + b):
        c = np.flatnonzero(donor * 10 + b == q); z[c, :P] = x[g.permutation(c)]
    return z


def std(x):
    x = x - x.mean(0); s = x.std(0); return np.divide(x, s, out=np.zeros_like(x), where=s > 1e-9)


def corr(x):
    x = std(x); return x[:, :P].T @ x[:, P:P + G] / len(x)


def ridge(x):
    """One penalty per gene by leave-one-out, closed form."""
    x = std(x); Y = x[:, P:P + G]; n = len(x); U, s, V = np.linalg.svd(x[:, :P], full_matrices=False); UY = U.T @ Y; best = np.full(G, np.inf); B = np.zeros((P, G))
    for a in AL:
        f = s**2 / (s**2 + a); h = U**2 @ f + 1 / n; e = (((Y - U @ (f[:, None] * UY)) / (1 - np.minimum(h, 1 - 1e-9))[:, None])**2).sum(0); m = e < best
        best[m] = e[m]; B[:, m] = V.T @ ((s / (s**2 + a))[:, None] * UY[:, m])
    return B


@njit(cache=True)
def _cd(A, c, b, lam, tol=1e-4, it=200):
    """Coordinate descent on 1/2 b'Ab - c'b + lam|b|, from b. r = c - Ab."""
    p = len(c); r = c - A @ b
    for _ in range(it):
        big = 0.
        for j in range(p):
            if A[j, j] < 1e-9: continue
            u = r[j] + A[j, j] * b[j]; v = np.sign(u) * max(abs(u) - lam, 0.) / A[j, j]; q = v - b[j]
            if q != 0.:
                for l in range(p): r[l] -= A[l, j] * q
                b[j] = v; big = max(big, abs(q))
        if big < tol: break




@njit(cache=True)
def _lasso_cell(z, nb, nl, folds):
    n = len(nb); W = np.zeros((P, G), np.float32)
    x = np.empty((n, P + G))
    for i in range(n):
        for j in range(P + G): x[i, j] = z[nb[i], j]
    for j in range(P + G):
        m = x[:, j].mean(); s = x[:, j].std()
        for i in range(n): x[i, j] = (x[i, j] - m) / s if s > 1e-9 else 0.
    X = np.ascontiguousarray(x[:, :P]); Y = np.ascontiguousarray(x[:, P:]); A = X.T @ X / n; Q = X.T @ Y / n; err = np.zeros((nl, G)); top = np.zeros(G)
    for t in range(G): top[t] = np.abs(Q[:, t]).max()
    for f in range(folds):
        tr = np.array([i for i in range(n) if i % folds != f]); te = np.array([i for i in range(n) if i % folds == f]); Xt = X[tr].copy(); Yt = Y[tr].copy(); mx = np.zeros(P); my = np.zeros(G)
        for j in range(P): mx[j] = Xt[:, j].mean(); Xt[:, j] -= mx[j]
        for t in range(G): my[t] = Yt[:, t].mean(); Yt[:, t] -= my[t]
        Af = Xt.T @ Xt / len(tr); Qf = Xt.T @ Yt / len(tr)
        for t in range(G):
            b = np.zeros(P); q = Qf[:, t].copy()
            for l in range(nl):
                _cd(Af, q, b, top[t] * .05**(l / (nl - 1)))
                for i in te:
                    e = Y[i, t] - my[t]
                    for j in range(P):
                        if b[j] != 0.: e -= b[j] * (X[i, j] - mx[j])
                    err[l, t] += e * e
    for t in range(G):
        if top[t] < 1e-9: continue
        b = np.zeros(P); q = Q[:, t].copy()
        for l in range(np.argmin(err[:, t]) + 1): _cd(A, q, b, top[t] * .05**(l / (nl - 1)))
        W[:, t] = b
    return W


@njit(cache=True, parallel=True)
def lasso_all(z, nn, nl=10, folds=5):
    """Lasso of every target on the TFs per neighbourhood; penalty by 5-fold cross-validation over 10 values."""
    W = np.zeros((len(nn), P, G), np.float32)
    for c in prange(len(nn)):
        W[c] = _lasso_cell(z, nn[c], nl, folds)
    return W


def tests(W, donor, ad, depth):
    """Per link: change with depth (one slope per donor) and AD against control (one mean per donor, at mid depth). Returns score and p for both."""
    D = len(ad); P, G = W.shape[1:]; S, M = np.zeros((D, P, G)), np.zeros((D, P, G))
    for d in range(D):
        c = donor == d; x = depth[c] - .5; X = np.c_[np.ones(c.sum()), x]; b = np.linalg.lstsq(X, W[c].reshape(c.sum(), -1), rcond=None)[0]; M[d], S[d] = b.reshape(2, P, G)
    out = []
    for eff, se, df in ((S.mean(0), S.std(0, ddof=1) / np.sqrt(D), D - 1), (M[ad].mean(0) - M[~ad].mean(0), np.sqrt(M[ad].var(0, ddof=1) / ad.sum() + M[~ad].var(0, ddof=1) / (~ad).sum()), D - 2)):
        p = 2 * tdist.sf(np.abs(np.divide(eff, se, out=np.zeros_like(eff), where=se > 1e-12)), df); out.append((np.abs(eff) / (se + np.median(se) + 1e-12), p))
    return out


def score(W, o):
    """Share of the top 30 links that truly change, share where only the TF is wrong, genes found, false alarms, signs."""
    kind, w0, grp = o["kind"], o["W"], o["grp"]; r = {}
    for q, name, (s, p) in zip((1, 2), ("depth", "ad"), tests(W, o["donor"], o["ad"], o["depth"])):
        y = kind == q; N = y.sum(); top = np.argsort(-(s + 1e-9 * np.random.default_rng(0).random(s.shape)).ravel())[:N]; i, t = np.unravel_index(top, s.shape); genes = y.any(0)
        r[f"{name}_hit"] = y[i, t].mean(); r[f"{name}_wrong_tf"] = np.mean([not y[a, b] and genes[b] for a, b in zip(i, t)])
        r[f"{name}_gene"] = genes[np.argsort(-s.max(0))[:N]].mean(); r[f"{name}_false"] = (p[:, ~genes] < .05).mean(); r[f"{name}_false_links"] = (p[(w0 != 0) & ~genes] < .05).mean()
        o_ = np.sort(p.ravel()); m = np.flatnonzero(o_ <= .1 * np.arange(1, p.size + 1) / p.size); call = p <= (o_[m[-1]] if len(m) else -1)
        r[f"{name}_called"] = call.sum(); r[f"{name}_called_right"] = y[call].mean() if call.any() else np.nan; r[f"{name}_called_found"] = (call & y).sum() / N
    r["hit"] = (r["depth_hit"] + r["ad_hit"]) / 2
    a = W.mean(0); c = (w0 != 0) & (kind == 0); r["plus_right"] = (a[c & (w0 > 0)] > 0).mean(); r["minus_right"] = (a[c & (w0 < 0)] < 0).mean()
    return r


def group_score(W, o, n=12):
    """Per TF the mean weight of its n strongest targets (with the sign they have on average), tested like a link. For simulations with +group."""
    a = W.mean(0); M = np.stack([(W[:, i, q] * np.sign(a[i, q])).mean(1) for i, q in enumerate(np.argsort(-np.abs(a), axis=1)[:, :n])], 1); r = {}
    for q, name, (s, p) in zip((1, 2), ("depth", "ad"), tests(M[:, :, None], o["donor"], o["ad"], o["depth"])):
        y = (o["kind"] == q).any(1); r[f"group_{name}_hit"] = y[np.argsort(-s[:, 0])[:y.sum()]].mean(); r[f"group_{name}_false"] = (p[~(o["kind"] > 0).any(1), 0] < .05).mean()
    r["group_hit"] = (r["group_depth_hit"] + r["group_ad_hit"]) / 2
    return r
