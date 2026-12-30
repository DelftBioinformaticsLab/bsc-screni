"""Which engine predicts a hidden SEA-AD cell best? python engines.py PREP OUT SUBCLASS_NUMBER LAMBERT.txt SCENIC.txt
Compares ridge with four ways to choose its penalty, plain kScReNI and the neighbours' plain average, all against the donor's average, so ks can be compared.
Shared penalties are chosen on one half of the donors and tested on the other. Only pooled means and standard errors over donors are written."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestRegressor

from settings import SEED, near, norm, pcs, variable

AL = np.logspace(-1, 6, 15); KS = [int(k) for k in os.environ.get("KS", "20 30 50 100").split()]; FK = [int(k) for k in os.environ.get("FK", "30 50").split()]; HVG = int(os.environ.get("HVG", 5000)); MIN = int(os.environ.get("MIN", 0))  # MIN: only donors with this many nuclei


def curve(X, Y, x, y, v):
    """For every penalty, and for no regulators at all (last row): leave-one-out error on the neighbours, and the error on the hidden cell."""
    n = len(X); mx, sx, my = X.mean(0), X.std(0), Y.mean(0); ok = sx > 1e-9; X = (X[:, ok] - mx[ok]) / sx[ok]; x = np.clip((x[ok] - mx[ok]) / sx[ok], -10, 10); Y = Y - my; U, s, V = np.linalg.svd(X, full_matrices=False); UY = U.T @ Y; vx = V @ x; E, S = [], []
    for a in AL:
        f = s**2 / (s**2 + a); h = U**2 @ f + 1 / n; E.append((((Y - U @ (f[:, None] * UY)) / (1 - np.minimum(h, 1 - 1e-9))[:, None])**2).mean(0)); S.append((y - my - (vx * s / (s**2 + a)) @ UY)**2)
    return np.array(E + [((Y * n / (n - 1))**2).mean(0)]) / v, np.array(S + [(y - my)**2]) / v


def main():
    prep, out, q = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]); out.mkdir(parents=True, exist_ok=True); lam, sce = (set(Path(f).read_text().split()) for f in sys.argv[4:6])
    S = [np.load(f, allow_pickle=True) for f in sorted(prep.glob("seen*.npz"))]; name, genes = str(S[0]["subs"][q]), S[0]["genes"].astype(str); share = sum(s["seen"][q] for s in S) / sum(s["n"][q] for s in S); L, C = np.isin(genes, list(lam)), np.isin(genes, list(sce)); X, w = [], []
    for f in sorted(prep.glob("who*.npy")):
        a = np.load(f); m = a[:, 0] == q
        if m.any(): X.append(sp.load_npz(prep / f.name.replace("who", "x").replace("npy", "npz"))[m]); w.append(a[m, 1])
    if q == 0: (out / "lambert_not_in_data.txt").write_text(" ".join(sorted(lam - set(genes))) + "\n")
    donor = np.concatenate(w) if w else np.array([]); ds, size = np.unique(donor, return_counts=True); ds = ds[size >= MIN]; D = len(ds)
    if D < 10: return print(name, "skipped: fewer than 10 donors with enough nuclei")
    keep = np.isin(donor, ds); X = sp.vstack(X).tocsr()[keep]; donor = donor[keep]; g = np.random.default_rng([SEED, 1]); A = X.copy(); A.data = g.binomial(X.data.astype(int), .8).astype("f4"); A.eliminate_zeros(); la = norm(A, np.asarray(A.sum(1)).ravel()).tocsr().log1p(); p = pcs(la, donor, variable(A, donor)[:HVG], 20)
    z = norm(X, np.asarray(X.sum(1)).ravel()).tocsr().log1p().tocsr(); ok = share >= .05; plain = np.flatnonzero(~L & ~C & ok); bn = np.digitize(share, [.05, .1, .2, .5]); T = np.concatenate([g.permutation(plain[bn[plain] == b])[:200] for b in range(1, 5)]); lists = {"SCENIC": np.flatnonzero(C & ok), "Lambert": np.flatnonzero(L & ok)}
    free = [i for i in g.permutation(plain) if i not in set(T)]; oth = []
    for i in lists["SCENIC"]:
        if not free: break
        oth.append(free.pop(int(np.argmin(np.abs(share[free] - share[i])))))
    lists["other genes"] = np.array(oth); c = np.concatenate([g.permutation(np.flatnonzero(donor == d))[:16] for d in ds]); nn = near(p, donor, c, max(KS)); v = z[:, T].toarray().var(0) + 1e-9; dc = donor[c]; Zt = z[:, T].toarray().astype("f4"); sh = {k: g.permutation(k) for k in KS}
    tot = {d: Zt[donor == d].sum(0) for d in ds}; num = {d: (donor == d).sum() for d in ds}; base = np.array([(Zt[i] - (tot[donor[i]] - Zt[i]) / (num[donor[i]] - 1))**2 for i in c]) / v
    names = [(k, s) for k in KS for s in ("SCENIC", "Lambert", "other genes", "shuffled")]
    def one(j):
        r = []
        for k, s in names:
            i = lists.get(s, lists["SCENIC"]); M = z[nn[j, :k]][:, i].toarray(); r.append(curve(M[sh[k]] if s == "shuffled" else M, Zt[nn[j, :k]], z[c[j], i].toarray().ravel(), Zt[c[j]], v))
        return np.array(r, "f4")
    R = np.array(Parallel(n_jobs=-1)(delayed(one)(j) for j in range(len(c)))); half = np.isin(dc, ds[g.permutation(D)[:D // 2]]); rows = []; err = {}
    for i, (k, s) in enumerate(names):
        E, H = R[:, i, 0], R[:, i, 1]; t = np.arange(len(T)); al = np.append(AL, np.inf); err[k, "average", ""] = H[:, -1]
        ch = {"own": E.argmin(1), "cell": np.repeat(E.mean(2).argmin(1)[:, None], len(t), 1), "gene": np.zeros((len(c), len(t)), int), "one": np.zeros((len(c), len(t)), int)}
        for h in (half, ~half): ch["gene"][h] = E[~h].mean(0).argmin(0); ch["one"][h] = E[~h].mean((0, 2)).argmin()
        for m, a in ch.items(): err[k, "ridge, " + m, s] = H[np.arange(len(c))[:, None], a, t]; rows.append(dict(kind="penalty", k=k, engine="ridge, " + m, regulators=s, median_penalty=np.median(al[a]), none=np.isinf(al[a]).mean()))
    # Plain kScReNI is slow: 4 cells per donor and 30 genes per detection range; the others are scored on the same cells and genes too.
    fc = np.concatenate([np.flatnonzero(dc == d)[:4] for d in ds]); ft = np.concatenate([np.flatnonzero(bn[T] == b)[:30] for b in range(1, 5)]); pred = np.flatnonzero(ok); raw = X[:, pred].tocsr(); at = np.searchsorted(pred, T)
    def forest(j, k):
        M, x = raw[nn[j, :k]].toarray(), raw[c[j]].toarray(); r = []
        for t in ft: u = np.delete(M, at[t], 1); r.append(RandomForestRegressor(100, max_features="sqrt", random_state=SEED).fit(u, Zt[nn[j, :k], t]).predict(np.delete(x, at[t], 1))[0])
        return (np.array(r) - Zt[c[j], ft])**2 / v[ft]
    F = Parallel(n_jobs=-1)(delayed(forest)(j, k) for k in FK for j in fc)
    def save(kind, e, b, d):
        B = np.array([b[d == x].mean() for x in ds])
        for (k, m, s), x in e.items(): y = np.array([x[d == i].mean() for i in ds]); a = np.array([e[k, "average", ""][d == i].mean() for i in ds]); f = lambda u: (u.mean() / B.mean() * 100, u.std(ddof=1) / D**.5 / B.mean() * 100); rows.append(dict(kind=kind, k=k, engine=m, regulators=s, gain=f(B - y)[0], se=f(B - y)[1], over_average=f(a - y)[0], over_average_se=f(a - y)[1]))
    save("all", err, base, dc)
    if FK: sub = {u: x[np.ix_(fc, ft)] for u, x in err.items() if u[0] in FK}; sub |= {(k, "plain kScReNI", ""): np.array(F[i * len(fc):(i + 1) * len(fc)]) for i, k in enumerate(FK)}; save("with kScReNI", sub, base[np.ix_(fc, ft)], dc[fc])
    d = pd.DataFrame(rows); d.insert(0, "subclass", name); d.insert(1, "donors", D); d.to_csv(out / f"engines_{q}.csv", index=False); print(name, "done,", D, "donors")


if __name__ == "__main__":
    main()
