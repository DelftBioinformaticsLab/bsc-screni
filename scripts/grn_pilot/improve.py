"""python improve.py PREP FIT OUT SUBCLASS LAMBERT.txt COLLECTRI.txt   Ways to get more signal, on the sample of the settings test (at most 1,000 nuclei per donor).
A. Networks per donor made in several ways. Do two halves of the donors agree, and do a TF's known targets (CollecTRI) get larger weights than another TF's known targets?
B. One network per nucleus that starts from the cell type's network of OTHER donors and only learns the difference from its own neighbours: does it predict a hidden nucleus better?
Pooled tables only. Depth and diagnosis aren't read."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from joblib import Parallel, delayed
from scipy.stats import rankdata

from nets import K, SEED, lognorm, near, ridge, ridge_all, scores

prep, fit, out, q = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]); out.mkdir(parents=True, exist_ok=True)
if not (fit / f"fit{q}.npz").exists(): print("skipped: no fit"); sys.exit()
f = dict(np.load(fit / f"fit{q}.npz")); keep, tf, a, total, genes = f["keep"], f["tf"], float(f["penalty"]), float(f["total"]), f["genes"]; X, w = [], []
for h in sorted(prep.glob("who*.npy")):
    o = np.load(h); m = o[:, 0] == q
    if m.any(): X.append(sp.load_npz(prep / h.name.replace("who", "x").replace("npy", "npz"))[m]); w.append(o[m, 1])
X, donor = sp.vstack(X).tocsr(), np.concatenate(w); ds = np.unique(donor); g = np.random.default_rng(SEED)
if len(ds) < 10: print("skipped: fewer than 10 donors"); sys.exit()


def without(x, C):
    """x with the columns of C regressed out."""
    Q = np.linalg.qr(np.c_[np.ones(len(C)), C])[0]; return x - Q @ (Q.T @ x)


def networks(x, cells, groups):
    """x: raw counts of one donor. Every network comes from the same nuclei."""
    full = lognorm(x, total); l = full[:, keep].toarray().astype("f8"); n = len(l); p = scores(full, f); t = np.asarray(x.sum(1)).ravel(); C = np.c_[np.log(t), np.log(np.diff(x.indptr))]; R = {}
    for k in (K, 300):
        nn = near(p, min(k, n - 1)); R[f"mean of networks per nucleus, k = {k}"] = sum(ridge(l[nn[c]], tf, a * nn.shape[1] / (K + 1)) for c in cells) / len(cells)
    b = a * n / (K + 1); R["all nuclei"] = ridge_all(l, tf, b); R["all nuclei, RNA amount removed"] = ridge_all(without(l, C), tf, b); R["all nuclei, 20 components removed"] = ridge_all(without(l, np.c_[C, p]), tf, b)
    nn = near(p, min(9, n - 1))[groups]; y = sp.vstack([sp.csr_matrix(x[i].sum(0)) for i in nn]).tocsr(); R["groups of 10 nuclei"] = ridge_all(lognorm(y, total)[:, keep].toarray(), tf, a * len(groups) / (K + 1)); return {k: v.astype("f4") for k, v in R.items()}


I = [np.flatnonzero(donor == d) for d in ds]; N = Parallel(8)(delayed(networks)(X[i], g.permutation(len(i))[:100], g.permutation(len(i))[:max(30, len(i) // 5)]) for i in I); share = np.asarray((X[:, keep] > 0).mean(0)).ravel(); known = np.zeros((len(tf), len(keep)), bool); at = {x: i for i, x in enumerate(genes)}; row = {genes[j]: i for i, j in enumerate(tf)}
for s in Path(sys.argv[6]).read_text().splitlines():
    u, v = s.split()
    if u in row and v in at and u != v: known[row[u], at[v]] = True
use = np.flatnonzero(known.sum(1) >= 10); rows = []; halves = [g.permutation(len(ds)) for _ in range(10)]; h = len(ds) // 2


def unit(M): M = M - M.mean(1, keepdims=True); return M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)


def agree(A, B, m=50):
    x, y = (np.argpartition(-np.abs(M), m, 1)[:, :m] for M in (A, B)); s = np.roll(np.arange(len(A)), len(A) // 2); r = unit(A) @ unit(B).T; o = lambda P, Q: np.mean([len(np.intersect1d(i, j)) for i, j in zip(P, Q)]) / m
    return dict(own=o(x, y), other=o(x, y[s]), profile_r=np.diag(r).mean(), other_r=np.diag(r[:, s]).mean(), same_sign=np.mean([(np.sign(A[i, x[i]]) == np.sign(B[i, x[i]])).mean() for i in range(len(A))]))


def auc(M):
    """Known targets against the rest, per TF; minus the same with the targets of another TF, because known targets are often just highly expressed genes."""
    if len(use) < 5: return np.nan, np.nan, np.nan
    e = []
    for i, z in zip(use, np.roll(use, len(use) // 2)): r = rankdata(np.abs(M[i])); e.append([(r[k].mean() - (k.sum() + 1) / 2) / (len(r) - k.sum()) for k in (known[i], known[z])])
    e = np.array(e); d = e[:, 0] - e[:, 1]; return e[:, 0].mean(), d.mean(), d.std(ddof=1) / len(d)**.5


for name in N[0]:
    S = np.stack([n[name] for n in N])
    for sub, c in (("all", share >= 0), ("seen in 20%+", share >= .2)):
        for how in ("average", "consistent"):
            fn = lambda i: S[i][:, :, c].mean(0) if how == "average" else (lambda m, s: m / (s + np.median(s)))(S[i][:, :, c].mean(0), S[i][:, :, c].std(0, ddof=1) / len(i)**.5); z = pd.DataFrame([agree(fn(p[:h]), fn(p[h:2 * h])) for p in halves[:10 if how == "average" else 5]]).mean(); r = dict(number=q, networks=name, genes=sub, donors_as=how, chance=50 / c.sum(), **z)
            if sub == "all": r["known"], r["known_minus_other"], r["known_se"] = auc(fn(np.arange(len(ds))))
            rows.append(r)
pd.DataFrame(rows).to_csv(out / f"agree_{q}.csv", index=False)

# B. y = neighbours' mean + c * (what the network of the other half of the donors says) + a local ridge on what is left
side = np.isin(np.arange(len(ds)), halves[0][:h]); T = g.permutation(np.setdiff1d(np.arange(len(keep)), tf))[:800]; oth = np.setdiff1d(np.arange(len(keep)), np.r_[tf, T]); free = list(g.permutation(oth)); match = []
for j in tf: match.append(free.pop(int(np.argmin(np.abs(share[free] - share[j])))) if free else tf[0])
AL = np.r_[np.logspace(2, 6, 9), np.inf]; CS = [0, .5, 1, 2, 4, 8]


def donor_parts(i): full = lognorm(X[i], total); return full[:, keep].tocsr(), scores(full, f)


L = [donor_parts(i) for i in I]; res = {}
for what, P in (("TFs", tf), ("other genes", np.array(match))):
    def whole(d): l = L[d][0]; x, y = l[:, P].toarray().astype("f8"), l[:, T].toarray().astype("f8"); sx, sy = x.std(0) + 1e-6, y.std(0) + 1e-6; x, y = (x - x.mean(0)) / sx, (y - y.mean(0)) / sy; return np.linalg.solve(x.T @ x + a * len(x) / (K + 1) * np.eye(len(P)), x.T @ y)
    B = Parallel(8)(delayed(whole)(d) for d in range(len(ds))); W = {s: sum(b for b, z in zip(B, side) if z == s) / (side == s).sum() for s in (True, False)}
    def one(d):
        l, p = L[d]; W0 = W[not side[d]]; nn = near(p, min(K, len(p) - 1)); x, y = l[:, P].toarray().astype("f8"), l[:, T].toarray().astype("f8"); sx, sy = x.std(0) + 1e-6, y.std(0) + 1e-6; E = []
        for c in np.random.default_rng([SEED, d]).permutation(len(p))[:16]:
            i = nn[c, 1:]; mx, my = x[i].mean(0), y[i].mean(0); U = np.clip((x[i] - mx) / sx, -10, 10); u = np.clip((x[c] - mx) / sx, -10, 10); V = (y[i] - my) / sy; v = (y[c] - my) / sy; G = U @ U.T; e, Q = np.linalg.eigh(G); k = Q.T @ (U @ u); r = []
            for s in CS:
                R = Q.T @ (V - s * U @ W0); t = v - s * u @ W0; r.append([((t - (k / (e + b)) @ R)**2).mean() if np.isfinite(b) else (t**2).mean() for b in AL])
            E.append(r)
        return np.mean(E, 0)
    res[what] = np.array(Parallel(8)(delayed(one)(d) for d in range(len(ds))))
r = []
for what, E in res.items():
    base = E[:, 0, -1]
    for name, M in (("own neighbours only (now)", E[:, :1]), ("cell type's network only", E[:, :, -1:]), ("both", E)):
        y = np.empty(len(ds)); best = []
        for s in (True, False): m = M[side != s].mean(0); j = np.unravel_index(m.argmin(), m.shape); y[side == s] = M[side == s][:, j[0], j[1]]; best.append((CS[j[0]], AL[j[1]] if M.shape[2] > 1 else np.inf))
        d = base - y; r.append(dict(number=q, regulators=what, network=name, gain=d.mean() / base.mean() * 100, se=d.std(ddof=1) / len(d)**.5 / base.mean() * 100, factor=np.mean([b[0] for b in best]), penalty=np.median([b[1] for b in best])))
pd.DataFrame(r).to_csv(out / f"predict_{q}.csv", index=False); print("done")
