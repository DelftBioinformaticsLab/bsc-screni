"""Read one block of the SEA-AD RNA file: python prep.py RNA.h5ad MAP.csv OUT BLOCK BLOCKS
Keeps the nuclei of our 27 donors. Writes detection counts per subclass (all nuclei) and raw counts of a sample (at most CAP per donor and subclass).
Prints no nucleus or donor IDs."""
import resource
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata.io import read_elem, sparse_dataset

SEED, CAP, MIN = 20051006, 1000, 120
rna, maps, out, b, B = sys.argv[1], sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]); out.mkdir(parents=True, exist_ok=True)
h = h5py.File(rna, "r"); L = sparse_dataset(h["layers/UMIs"])  # only the rows asked for are read; read_h5ad(backed="r") loads the whole layer
index = lambda e: np.asarray(read_elem(h[e][h[e].attrs["_index"]])).astype(str)
o = pd.DataFrame({c: np.asarray(read_elem(h["obs"][c])).astype(str) for c in ("Subclass", "Donor ID")}, index=index("obs")); genes = index("var")
ours = o.index.astype(str).isin(pd.read_csv(maps, usecols=["nucleus_id"])["nucleus_id"].astype(str)); subs = sorted(o.Subclass[ours].unique())
donor = pd.factorize(o["Donor ID"], sort=True)[0]; sub = pd.Categorical(o.Subclass, categories=subs).codes; keep = np.zeros(len(o), bool); g = np.random.default_rng(SEED)
for _, i in pd.Series(np.flatnonzero(ours)).groupby([sub[ours], donor[ours]]):
    if len(i) >= MIN: keep[g.permutation(i.to_numpy())[:CAP]] = True
lo, hi = np.linspace(0, len(o), B + 1).astype(int)[b:b + 2]; seen = np.zeros((len(subs), len(genes)), int); rows, who = [], []
for s in range(lo, hi, 5000):
    e = min(s + 5000, hi); m = np.flatnonzero(ours[s:e])
    if not len(m): continue
    x = sp.csr_matrix(L[s:e])[m]; k = keep[s:e][m]
    for q in np.unique(sub[s:e][m]): seen[q] += np.asarray((x[sub[s:e][m] == q] > 0).sum(0)).ravel()
    rows.append(x[k].astype("f4")); who.append(np.c_[sub[s:e][m][k], donor[s:e][m][k]])
if rows:
    x = sp.vstack(rows).tocsr(); assert np.allclose(x.data, np.round(x.data)), "not raw counts"
    sp.save_npz(out / f"x{b}.npz", x); np.save(out / f"who{b}.npy", np.vstack(who))
n = np.bincount(sub[lo:hi][ours[lo:hi]], minlength=len(subs)); np.savez(out / f"seen{b}.npz", seen=seen, n=n, subs=np.array(subs), genes=genes.astype(str))
print("block", b, "nuclei of our donors:", int(ours[lo:hi].sum()), "sampled:", int(keep[lo:hi].sum()))
print("peak memory, GB:", round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == "darwin" else 1e6), 1))
