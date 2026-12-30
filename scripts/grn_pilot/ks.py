"""python ks.py READ FIT OUT SUBCLASS   Which k gives networks that repeat? Uses donors with enough nuclei, and equally many nuclei for every k and every half.
1. Two halves of ONE donor's nuclei (neighbours only from the same half) against halves of two DIFFERENT donors. Disagreement within a donor is noise; what is added between donors is a real or technical difference between donors.
2. (Biased below zero, replaced by one.py.) One nucleus: its 2k nearest nuclei are dealt into two sets of k. Does what makes this nucleus differ from the donor's average come back in the other set?
Writes pooled tables only. Depth, diagnosis and donor traits aren't read."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from joblib import Parallel, delayed

from modules import rows
from nets import K, SEED, lognorm, near, ridge, ridge_all, scores

read, fit, out, q = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]); out.mkdir(parents=True, exist_ok=True); cpu = int(os.environ.get("SLURM_CPUS_PER_TASK", 4)); KS, NETS, ONE, DONORS = tuple(map(int, os.environ.get("KS", "50 100 200 400").split())), 160, 40, 12; SIZES = tuple(map(int, os.environ.get("SIZES", "500 300 150").split()))
if not (fit / f"fit{q}.npz").exists(): print("skipped: no fit"); sys.exit()
f = dict(np.load(fit / f"fit{q}.npz")); keep, tf, a, total = f["keep"], f["tf"], float(f["penalty"]), float(f["total"]); X, w = [], []
for h in sorted(read.glob("who*.npy")):
    o = np.load(h); m = o[:, 1] == q
    if m.any(): X.append(sp.load_npz(read / h.name.replace("who", "x").replace("npy", "npz"))[m]); w.append(o[m])
if not X: print("skipped: no nuclei"); sys.exit()
X, w = sp.vstack(X).tocsr(), np.vstack(w); i = np.argsort(w[:, 0]); X, w = X[i], w[i]; g = np.random.default_rng(SEED); ds, c = np.unique(w[:, 2], return_counts=True)
n = next((n for n in SIZES if (c >= 2 * n).sum() >= 5), None) or next((n for n in SIZES if (c >= 2 * n).sum() >= 2), None)
if n is None: print("skipped: too few donors with enough nuclei"); sys.exit()
ds = g.permutation(ds[c >= 2 * n])[:DONORS]; cols = np.sort(g.permutation(len(keep))[:2000]); H, one = {}, []


def total_net(l, nn, c, b): return sum(ridge(l[nn[i]].toarray(), tf, b) for i in c).astype("f4")


def small(l, i, b): return ridge(l[i].toarray(), tf, b)[:, cols].astype("f4")


def corr(A, B): return (rows(A) * rows(B)).sum(1).mean()


with Parallel(cpu) as pool:
    for d in ds:
        i = g.permutation(np.flatnonzero(w[:, 2] == d)); full = lognorm(X[i], total); l = full[:, keep].tocsr(); p = scores(full, f)
        for s in (0, 1):
            r = slice(s * n, (s + 1) * n); lh = l[r]; at = g.permutation(n)[:NETS]
            for k in KS:
                if k < n - 1: nn = near(p[r], k); H[k, d, s] = sum(pool(delayed(total_net)(lh, nn, c, a * (k + 1) / (K + 1)) for c in np.array_split(at, cpu))) / len(at)
            H["all", d, s] = ridge_all(lh.toarray(), tf, a * n / (K + 1)).astype("f4")
        at = g.permutation(len(i))[:ONE]
        for k in KS:
            if 4 * k > len(i): continue
            b = a * k / (K + 1); r = {}
            # random: 2k random nuclei instead of the nearest. Two sets from one limited pool are slightly opposite, and this shows by how much.
            for what, nn in (("same_nucleus", near(p, 2 * k)[at, 1:]), ("random_sets", np.array([g.permutation(len(i))[:2 * k] for _ in at]))):
                A, B = (np.stack(pool(delayed(small)(l, v[s::2], b) for v in nn)) for s in (0, 1))
                if what == "same_nucleus": r["whole_network"] = np.mean([corr(x, y) for x, y in zip(A, B)])
                A -= A.mean(0); B -= B.mean(0); r[what] = np.mean([corr(x, y) for x, y in zip(A, B)])
                if what == "same_nucleus": r["other_nucleus"] = np.mean([corr(x, y) for x, y in zip(A, np.roll(B, 1, 0))])
            one.append(dict(number=q, k=k, **r))


def agree(A, B, m=50):
    x, y = (np.argpartition(-np.abs(M), m, 1)[:, :m] for M in (A, B)); o = lambda P, Q: np.mean([len(np.intersect1d(u, v)) for u, v in zip(P, Q)]) / m
    return dict(own=o(x, y), other=o(x, np.roll(y, len(y) // 2, 0)), profile_r=corr(A, B), same_sign=np.mean([(np.sign(A[j, x[j]]) == np.sign(B[j, x[j]])).mean() for j in range(len(A))]))


R = []
for k in (*KS, "all"):
    if (k, ds[0], 0) not in H: continue
    for j, d in enumerate(ds):
        R.append(dict(pair="same donor", k=k, **agree(H[k, d, 0], H[k, d, 1])))
        for t in (1, 2):
            if t < len(ds): R.append(dict(pair="different donors", k=k, **agree(H[k, d, 0], H[k, ds[(j + t) % len(ds)], 1])))
r = pd.DataFrame(R).assign(k=lambda x: x.k.astype(str)).groupby(["pair", "k"]).mean().reset_index(); r.insert(0, "number", q); r["donors"], r["half"], r["chance"] = len(ds), n, 50 / len(keep); r.to_csv(out / f"ks_{q}.csv", index=False)
if one: pd.DataFrame(one).groupby(["number", "k"]).mean().reset_index().to_csv(out / f"one_{q}.csv", index=False)
print("done")
