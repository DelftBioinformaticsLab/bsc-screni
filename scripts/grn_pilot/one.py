"""python one.py READ FIT OUT SUBCLASS   Does what makes ONE nucleus differ from its donor's average come back in other nuclei?
Replaces part 2 of ks.py, which dealt one list of neighbours into two sets: those sets are pushed apart, so it was negative without any signal.
Here a donor's nuclei are first split into two separate halves. A nucleus gets k neighbours from each half, so the two networks share nothing and chance is 0.
Writes pooled tables only. Depth, diagnosis and donor traits aren't read."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from joblib import Parallel, delayed
from sklearn.neighbors import NearestNeighbors

from modules import rows
from nets import K, SEED, lognorm, ridge, scores

KS, ONE, DONORS = tuple(map(int, os.environ.get("KS", "50 100 200 400").split())), 60, 12


def corr(A, B): return (rows(A) * rows(B)).sum(1).mean()


def small(l, i, tf, b, cols): return ridge(np.asarray(l[i].todense() if sp.issparse(l) else l[i]), tf, b)[:, cols].astype("f4")


def check(l, p, tf, a, k, g, cols, pool):
    """l: nuclei x genes (log), p: components. Returns the agreement of a nucleus's own difference, of two different nuclei, and of the average network."""
    o = g.permutation(len(p)); h = len(p) // 2; at = g.permutation(len(p))[:ONE]; N = []
    for s in (o[:h], o[h:]):
        r = NearestNeighbors(n_neighbors=k + 1).fit(p[s]).kneighbors(p[at], return_distance=False); nn = [s[x][s[x] != c][:k] for x, c in zip(r, at)]; N.append(np.stack(pool(delayed(small)(l, i, tf, a * k / (K + 1), cols) for i in nn)))
    m = [x.mean(0) for x in N]; A, B = (x - y for x, y in zip(N, m)); return dict(same_nucleus=np.mean([corr(x, y) for x, y in zip(A, B)]), other_nucleus=np.mean([corr(x, y) for x, y in zip(A, np.roll(B, 1, 0))]), average_network=corr(*m))


def main():
    read, fit, out, q = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]); out.mkdir(parents=True, exist_ok=True)
    if not (fit / f"fit{q}.npz").exists(): return print("skipped: no fit")
    f = dict(np.load(fit / f"fit{q}.npz")); X, w = [], []
    for h in sorted(read.glob("who*.npy")):
        o = np.load(h); m = o[:, 1] == q
        if m.any(): X.append(sp.load_npz(read / h.name.replace("who", "x").replace("npy", "npz"))[m]); w.append(o[m])
    if not X: return print("skipped: no nuclei")
    X, w = sp.vstack(X).tocsr(), np.vstack(w); i = np.argsort(w[:, 0]); X, w = X[i], w[i]; g = np.random.default_rng(SEED); ds, c = np.unique(w[:, 2], return_counts=True); cols = np.sort(g.permutation(len(f["keep"]))[:2000]); res = []
    with Parallel(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as pool:
        for d in g.permutation(ds[c >= 4 * min(KS)])[:DONORS]:
            i = np.flatnonzero(w[:, 2] == d); full = lognorm(X[i], float(f["total"])); p = scores(full, f); l = full[:, f["keep"]].tocsr()
            for k in KS:
                if 4 * k <= len(i): res.append(dict(number=q, k=k, donors=1, **check(l, p, f["tf"], float(f["penalty"]), k, g, cols, pool)))
    if res: r = pd.DataFrame(res); r.groupby(["number", "k"]).agg(dict(donors="sum", same_nucleus="mean", other_nucleus="mean", average_network="mean")).reset_index().to_csv(out / f"one2_{q}.csv", index=False)
    print("done")


if __name__ == "__main__": main()
