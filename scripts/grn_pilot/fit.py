"""python fit.py PREP OUT SUBCLASS LAMBERT.txt   What all donors share, per cell type: genes, TFs, variable genes, components and the one ridge penalty.
PREP is the sample of the settings test (at most 1,000 nuclei per donor)."""
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from joblib import Parallel, delayed
from sklearn.decomposition import PCA

from nets import CUT, HVG, K, PCS, SEED, lognorm, near, scores

sys.path.insert(0, str(Path(__file__).resolve().parent)); from settings import variable
AL = np.logspace(-1, 6, 15); prep, out, q = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
S = [np.load(f, allow_pickle=True) for f in sorted(prep.glob("seen*.npz"))]; name, genes = str(S[0]["subs"][q]), S[0]["genes"].astype(str); share = sum(s["seen"][q] for s in S) / sum(s["n"][q] for s in S); X, w = [], []
for f in sorted(prep.glob("who*.npy")):
    a = np.load(f); m = a[:, 0] == q
    if m.any(): X.append(sp.load_npz(prep / f.name.replace("who", "x").replace("npy", "npz"))[m]); w.append(a[m, 1])
donor = np.concatenate(w) if w else np.array([]); ds = np.unique(donor)
if len(ds) < 3: print(name, "skipped: fewer than 3 donors with 120 nuclei"); sys.exit()
X = sp.vstack(X).tocsr(); total = float(np.median(np.asarray(X.sum(1)).ravel())); l = lognorm(X, total); hvg = variable(X, donor)[:HVG]; keep = np.flatnonzero(share >= CUT); tf = np.flatnonzero(np.isin(genes[keep], Path(sys.argv[4]).read_text().split()))
z = l[:, hvg].toarray(); sd = z.std(0) + 1e-6
for d in ds: z[donor == d] -= z[donor == d].mean(0)
p = PCA(PCS, random_state=SEED, svd_solver="randomized").fit(np.clip(z / sd, -10, 10)); f = dict(hvg=hvg, sd=sd, pca_mean=p.mean_, pca=p.components_); g = np.random.default_rng(SEED); l = l[:, keep].tocsr(); v = np.asarray(l.multiply(l).mean(0)).ravel() - np.asarray(l.mean(0)).ravel()**2 + 1e-9; full = lognorm(X, total); N = []
for d in ds: i = np.flatnonzero(donor == d); r = near(scores(full[i], f)); N += [i[r[c]] for c in g.permutation(len(i))[:16]]


def loo(i):
    """Leave-one-out error per penalty, mean over genes. TF targets are left out here, as a TF may not predict itself."""
    x = l[i].toarray().astype("f8"); T = x[:, tf]; T = T - T.mean(0); s = T.std(0); T = T[:, s > 1e-6] / s[s > 1e-6]; no = np.ones(len(keep), bool); no[tf] = False; Y = x[:, no]; Y = Y - Y.mean(0); U, e, _ = np.linalg.svd(T, full_matrices=False); UY = U.T @ Y; r = []
    for a in AL: c = e**2 / (e**2 + a); h = U**2 @ c + 1 / len(x); r.append(((((Y - U @ (c[:, None] * UY)) / (1 - np.minimum(h, 1 - 1e-9))[:, None])**2).mean(0) / v[no]).mean())
    return r


E = np.array(Parallel(-1)(delayed(loo)(i) for i in N)); a = AL[E.mean(0).argmin()]; np.savez(out / f"fit{q}.npz", name=name, genes=genes[keep], keep=keep, tf=tf, total=total, penalty=a, **f); print(name, "genes", len(keep), "TFs", len(tf), "penalty", round(a, 1))
