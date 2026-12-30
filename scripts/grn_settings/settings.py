"""Score the settings on one subclass: python settings.py PREP OUT SUBCLASS_NUMBER LAMBERT.txt SCENIC.txt
1. counts: genes and TFs left at each detection cut-off (all nuclei).
2. neighbours: each count goes to part A (80%) or part B (20%) at random. Neighbours come from A; their mean predicts B of the cell itself, compared with the donor's mean.
3. regulators: ridge on a cell's neighbours predicts the cell itself, which is left out, compared with the neighbours' mean.
Writes means and standard errors over donors, only for subclasses with at least 10 donors. No donor or cell leaves this script; depth and AD aren't read."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

SEED = 20051006; HV = [500, 1000, 2000, 3000, 5000]; PC = [10, 20, 30, 50]; KS = [10, 20, 30, 50, 100]; BINS = [.01, .02, .05, .1, .2, .5, 1.01]; AL = np.logspace(-1, 6, 15)


def variable(x, donor):
    """Rank genes by variance beyond what their mean predicts (as in Seurat v3), per donor; then the median rank."""
    r = []
    for d in np.unique(donor):
        y = x[donor == d]; n = y.shape[0]; m = np.asarray(y.mean(0)).ravel(); v = np.asarray(y.multiply(y).mean(0)).ravel() - m**2; ok = (m > 0) & (v > 0); s = np.full(len(m), np.inf)
        s[ok] = 10**(np.polyval(np.polyfit(np.log10(m[ok]), np.log10(v[ok]), 2), np.log10(m[ok])) / 2); top = m + s * np.sqrt(n); c = y.tocsc(copy=True); j = np.repeat(np.arange(len(m)), np.diff(c.indptr))
        c.data = np.minimum(c.data, top[j]); q = np.where(ok, (np.asarray(c.multiply(c).sum(0)).ravel() - 2 * m * np.asarray(c.sum(0)).ravel() + n * m**2) / np.where(ok, s, 1)**2 / (n - 1), 0); r.append(np.argsort(np.argsort(-q)))
    return np.argsort(np.median(r, 0), kind="stable")


def norm(x, t): return sp.diags(np.median(t) / np.maximum(t, 1)) @ x


def pcs(l, donor, genes, n):
    z = l[:, genes].toarray(); s = z.std(0) + 1e-6
    for d in np.unique(donor): z[donor == d] -= z[donor == d].mean(0)
    return PCA(n, random_state=SEED, svd_solver="randomized").fit_transform(np.clip(z / s, -10, 10))


def near(p, donor, cells, k):
    out = np.zeros((len(cells), k), int)
    for d in np.unique(donor[cells]):
        c = np.flatnonzero(donor == d); q = np.flatnonzero(donor[cells] == d); i = c[NearestNeighbors(n_neighbors=k + 1).fit(p[c]).kneighbors(p[cells[q]], return_distance=False)]
        for a, r in zip(q, i): out[a] = r[r != cells[a]][:k]
    return out


def ridge_predict(X, Y, x):
    """Ridge with a leave-one-out penalty per gene, as in our networks. Predicts one new cell."""
    mx, sx, my = X.mean(0), X.std(0), Y.mean(0); ok = sx > 1e-9; X = (X[:, ok] - mx[ok]) / sx[ok]; x = np.clip((x[ok] - mx[ok]) / sx[ok], -10, 10); Y = Y - my
    U, s, V = np.linalg.svd(X, full_matrices=False); UY = U.T @ Y; vx = V @ x; best = np.full(Y.shape[1], np.inf); out = my.copy()
    for a in AL:
        f = s**2 / (s**2 + a); h = U**2 @ f + 1 / len(X); e = (((Y - U @ (f[:, None] * UY)) / (1 - np.minimum(h, 1 - 1e-9))[:, None])**2).sum(0); m = e < best; best[m] = e[m]; out[m] = my[m] + (vx * s / (s**2 + a)) @ UY[:, m]
    return out


def pool(v, donor):
    """Mean and standard error over donors of a cells x columns table."""
    m = np.array([v[donor == d].mean(0) for d in np.unique(donor)]); return m, m.mean(0), m.std(0, ddof=1) / np.sqrt(len(m))


def main():
    prep, out, q = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]); out.mkdir(parents=True, exist_ok=True); lam, sce = (set(Path(f).read_text().split()) for f in sys.argv[4:6])
    S = [np.load(f, allow_pickle=True) for f in sorted(prep.glob("seen*.npz"))]; subs, genes = S[0]["subs"], S[0]["genes"].astype(str); name = str(subs[q]); share = sum(s["seen"][q] for s in S) / sum(s["n"][q] for s in S)
    L, C = np.isin(genes, list(lam)), np.isin(genes, list(sce))
    X, w = [], []
    for f in sorted(prep.glob("who*.npy")):
        a = np.load(f); m = a[:, 0] == q
        if m.any(): X.append(sp.load_npz(prep / f.name.replace("who", "x").replace("npy", "npz"))[m]); w.append(a[m, 1])
    donor = np.concatenate(w) if w else np.array([]); D = len(np.unique(donor))
    if D < 10: return print(name, "skipped: fewer than 10 donors with enough nuclei")
    pd.DataFrame([dict(subclass=name, cutoff=c, genes=int((share >= c).sum()), lambert=int((L & (share >= c)).sum()), scenic=int((C & (share >= c)).sum())) for c in (.01, .02, .05, .1, .2)]).to_csv(out / f"counts_{q}.csv", index=False)
    X = sp.vstack(X).tocsr(); g = np.random.default_rng(SEED); A = X.copy(); A.data = g.binomial(X.data.astype(int), .8).astype("f4"); B = X - A; tot = np.asarray(X.sum(1)).ravel(); A.eliminate_zeros(); na = norm(A, np.asarray(A.sum(1)).ravel()).tocsr(); l = na.log1p()
    order = variable(A, donor); cells = np.sort(np.concatenate([g.permutation(np.flatnonzero(donor == d))[:120] for d in np.unique(donor)])); dc = donor[cells]
    use = np.flatnonzero(share >= .01); bins = np.digitize(share[use], BINS) - 1; nb = norm(B, np.asarray(B.sum(1)).ravel()).tocsr()[:, use]; na = na[:, use].tocsr(); b = nb[cells].toarray(); f = np.asarray(nb.mean(0)).ravel() / np.maximum(np.asarray(na.mean(0)).ravel(), 1e-9)
    v = np.asarray(nb.multiply(nb).mean(0)).ravel() - np.asarray(nb.mean(0)).ravel()**2 + 1e-9; w5 = bins >= 2
    def by(e): return np.c_[e[:, w5].mean(1), np.column_stack([e[:, bins == i].mean(1) if (bins == i).any() else np.full(len(e), np.nan) for i in range(6)])]
    base = np.zeros_like(b)
    for d in np.unique(dc):
        c = np.flatnonzero(donor == d); s = np.asarray(na[c].sum(0)).ravel(); i = np.flatnonzero(dc == d); base[i] = (s - na[cells[i]].toarray()) / (len(c) - 1)
    e0 = by((b - base * f)**2 / v); P = {h: pcs(l, donor, order[:h], max(PC)) for h in HV}; P["random 2000"] = pcs(l, donor, g.permutation(np.flatnonzero(share >= .01))[:2000], max(PC)); rows, gains = [], {}
    for h, p in P.items():
        for n in PC:
            nn = near(p[:, :n], donor, cells, max(KS))
            for k in KS:
                W = sp.csr_matrix((np.full(len(cells) * k, 1 / k), nn[:, :k].ravel(), np.arange(0, len(cells) * k + 1, k)), shape=(len(cells), len(donor))); gains[h, n, k] = pool(e0 - by((b - (W @ na).toarray() * f)**2 / v), dc)
    best = max((x for x in gains if x[0] != "random 2000"), key=lambda x: gains[x][1][0]); G0 = gains[best][0][:, 0]
    for (h, n, k), (m, mu, se) in gains.items():
        d = m[:, 0] - G0; rows.append(dict(subclass=name, donors=D, hvg=h, pcs=n, k=k, gain=mu[0], se=se[0], behind_best=-d.mean(), behind_se=d.std(ddof=1) / np.sqrt(D), **{f"bin{i}": mu[i + 1] for i in range(6)}, **{f"bin{i}_se": se[i + 1] for i in range(6)}))
    pd.DataFrame(rows).to_csv(out / f"neighbours_{q}.csv", index=False)
    # Regulators. Neighbours at 2,000 genes and 50 components; all counts of the cell, because a gene is never predicted from itself.
    z = norm(X, tot).tocsr().log1p().tocsr(); ok = share >= .05; plain = np.flatnonzero(~L & ~C & (share >= .01)); lists = {"lambert": np.flatnonzero(L & ok), "scenic": np.flatnonzero(C & ok)}; free = [i for i in g.permutation(plain) if share[i] >= .05]; rnd = []
    for i in lists["lambert"]:  # other genes that are detected equally often
        if not free: break
        rnd.append(free.pop(int(np.argmin(np.abs(share[free] - share[i])))))
    lists["other genes"] = np.array(rnd); rest = np.setdiff1d(plain, rnd); bn = np.digitize(share[rest], BINS) - 1; T = np.concatenate([g.permutation(rest[bn == i])[:200] for i in range(6)]); bt = np.digitize(share[T], BINS) - 1
    pick = np.concatenate([g.permutation(np.flatnonzero(dc == d))[:16] for d in np.unique(dc)]); nn = near(P[2000], donor, cells[pick], max(KS)); vt = z[:, T].toarray().var(0) + 1e-9; sh = [g.permutation(k) for k in KS for _ in range(1)]
    def one(j):
        c = cells[pick[j]]; y = z[c, T].toarray().ravel(); r = []
        for k, pm in zip(KS, sh):
            if k == 10: continue
            Y = z[nn[j, :k]][:, T].toarray(); m0 = (y - Y.mean(0))**2 / vt
            for s, i in lists.items():
                Xn, xc = z[nn[j, :k]][:, i].toarray(), z[c, i].toarray().ravel(); r.append(m0 - (y - ridge_predict(Xn, Y, xc))**2 / vt)
                if s == "lambert": r.append(m0 - (y - ridge_predict(Xn[pm], Y, xc))**2 / vt)
            r.append(m0)
        return np.array(r)
    R = np.array(Parallel(n_jobs=-1)(delayed(one)(j) for j in range(len(pick)))); names = [(k, s) for k in KS[1:] for s in ("lambert", "shuffled TFs", "scenic", "other genes", "error")]; rows = []; dp = dc[pick]
    for i, (k, s) in enumerate(names):
        if s == "error": continue
        for t in range(-1, 6):
            c = bt >= 2 if t < 0 else bt == t
            if not c.any(): continue
            ref = R[:, names.index((k, "error"))][:, c].mean(1); m, mu, se = pool(R[:, i][:, c].mean(1)[:, None], dp); lm = pool((R[:, i] - R[:, names.index((k, "lambert"))])[:, c].mean(1)[:, None], dp)
            rows.append(dict(subclass=name, donors=D, k=k, regulators=s, n_reg=len(lists.get(s, lists["lambert"])), bin="5%+" if t < 0 else t, gain=mu[0] / ref.mean(), se=se[0] / ref.mean(), vs_lambert=lm[1][0] / ref.mean(), vs_lambert_se=lm[2][0] / ref.mean()))
    pd.DataFrame(rows).to_csv(out / f"regulators_{q}.csv", index=False); print(name, "done,", D, "donors")


if __name__ == "__main__":
    main()
