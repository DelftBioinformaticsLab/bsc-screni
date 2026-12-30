"""python build.py READ FIT OUT SUBCLASS   One ridge network per nucleus. Saves the recipe (neighbours and penalty, by row number in the RNA file) and each donor's mean network, and checks that a network can be rebuilt from the recipe.
Then times plain kScReNI on a few of the same nuclei. Only totals per cell type go to the pooled table."""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from joblib import Parallel, delayed

from nets import K, SEED, lognorm, near, ridge, ridge_all, scores

read, fit, out, q = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]); out.mkdir(parents=True, exist_ok=True); cpu = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
if not (fit / f"fit{q}.npz").exists(): print("skipped: no fit"); sys.exit()
f = dict(np.load(fit / f"fit{q}.npz")); keep, tf, a, total = f["keep"], f["tf"], float(f["penalty"]), float(f["total"]); X, w = [], []
for h in sorted(read.glob("who*.npy")):
    o = np.load(h); m = o[:, 1] == q
    if m.any(): X.append(sp.load_npz(read / h.name.replace("who", "x").replace("npy", "npz"))[m]); w.append(o[m])
if not X: print("skipped: no nuclei"); sys.exit()
X, w = sp.vstack(X).tocsr(), np.vstack(w); i = np.argsort(w[:, 0]); X, w = X[i], w[i]; g = np.random.default_rng(SEED); M, n, sec, skipped, same = [], 0, 0., 0, True; ks = []


def part(l, nn, c): return sum(ridge(l[nn[i]].toarray(), tf, a) for i in c).astype("f4")


for d in np.unique(w[:, 2]):
    i = np.flatnonzero(w[:, 2] == d)
    if len(i) <= K: skipped += 1; continue
    t = time.time(); full = lognorm(X[i], total); nn = near(scores(full, f)); l = full[:, keep].tocsr(); S = sum(Parallel(cpu)(delayed(part)(l, nn, c) for c in np.array_split(np.arange(len(i)), min(cpu, len(i))))) / len(i); sec += time.time() - t; n += len(i); M.append(S)
    np.savez_compressed(out / f"recipe_{q}_{d}.npz", rows=w[i, 0], neighbours=nn, penalty=a, total=total); np.save(out / f"mean_{q}_{d}.npy", S.astype("f2")); np.save(out / f"whole_{q}_{d}.npy", ridge_all(l.toarray(), tf, a * len(i) / (K + 1)).astype("f2"))
    r = np.load(out / f"recipe_{q}_{d}.npz"); c = int(g.integers(len(i))); at = np.searchsorted(w[i, 0], r["rows"][r["neighbours"][c]]); same &= np.array_equal(ridge(lognorm(X[i][at], float(r["total"]))[:, keep].toarray(), tf, float(r["penalty"])), ridge(l[nn[c]].toarray(), tf, a))
    ks.append((X[i][:, keep].tocsr(), nn))
if not M: print(f["name"], "skipped: no donor with more than 100 nuclei"); sys.exit()


def top(S, m=50): return np.argsort(-np.abs(S), axis=1)[:, :m]


own, other, sign = [], [], []
for x in range(len(M)):
    for y in range(x + 1, len(M)):
        A, B = top(M[x]), top(M[y]); s = np.roll(np.arange(len(tf)), len(tf) // 2); ov = lambda P, Q: np.mean([len(np.intersect1d(p, r)) / 50 for p, r in zip(P, Q)]); own.append(ov(A, B)); other.append(ov(A, B[s])); sign.append(np.mean([(np.sign(M[x][j, A[j]]) == np.sign(M[y][j, A[j]])).mean() for j in range(len(tf))]))
row = dict(subclass=str(f["name"]), donors=len(M), skipped=skipped, nuclei=n, genes=len(keep), tfs=len(tf), penalty=a, ridge_core_s=sec * cpu / n, recipe_mb=sum(p.stat().st_size for p in out.glob(f"recipe_{q}_*")) / 1e6, rebuilt=same, own_tf=np.mean(own) if own else np.nan, other_tf=np.mean(other) if other else np.nan, same_sign=np.mean(sign) if sign else np.nan, chance=50 / len(keep)); pd.DataFrame([row]).to_csv(out / f"table_{q}.csv", index=False); print(row["subclass"], "networks done")
if os.environ.get("TARGETS") == "0": sys.exit()
from signed_forest import signed_forest
c, nn = ks[0]; e = nn[g.permutation(len(nn))[:cpu]]; u, e = np.unique(e, return_inverse=True); e = e.reshape(-1, K + 1); x = c[u].toarray().astype("f8"); T = g.permutation(len(keep))[:int(os.environ.get("TARGETS", 100))]; r = np.arange(len(keep)); signed_forest(x[:, :50], e[:1], r[:50], 2, 7, 1, 99, 1, SEED, None, np.array([0])); t = time.time()
signed_forest(x, e, r, 100, int(len(r)**.5), 1, 99, 1, SEED, None, T); row["kscreni_core_s"] = (time.time() - t) * min(cpu, len(e)) / len(e) * len(keep) / len(T); pd.DataFrame([row]).to_csv(out / f"table_{q}.csv", index=False); print("kScReNI timed")
