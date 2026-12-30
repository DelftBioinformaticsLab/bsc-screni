"""python read.py RNA.h5ad MAP.csv OUT BLOCK BLOCKS DONORS   Raw counts of every nucleus of DONORS donors, drawn at random (depth and diagnosis aren't read).
A nucleus is stored by its row number in the RNA file. Block 0 also counts, per cell type, what k = 100 keeps over all our donors. Prints no nucleus or donor IDs."""
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata.io import read_elem, sparse_dataset

from nets import K, SEED

out, b, B, D = Path(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]); out.mkdir(parents=True, exist_ok=True); h = h5py.File(sys.argv[1], "r"); L = sparse_dataset(h["layers/UMIs"])
index = lambda e: np.asarray(read_elem(h[e][h[e].attrs["_index"]])).astype(str)
o = pd.DataFrame({c: np.asarray(read_elem(h["obs"][c])).astype(str) for c in ("Subclass", "Donor ID")}); ours = pd.Index(index("obs")).isin(pd.read_csv(sys.argv[2], usecols=["nucleus_id"])["nucleus_id"].astype(str)); subs = sorted(o.Subclass[ours].unique())
donor = pd.factorize(o["Donor ID"], sort=True)[0]; sub = pd.Categorical(o.Subclass, categories=subs).codes; pick = np.random.default_rng(SEED).permutation(np.unique(donor[ours]))[:D]; m = ours & np.isin(donor, pick)
if b == 0:
    c = h["obs"]["__categories"]["Subclass"] if "__categories" in h["obs"] and "Subclass" in h["obs"]["__categories"] else None; c = None if c is None else np.asarray(read_elem(c)).astype(str)
    pd.DataFrame(dict(number=range(len(subs)), code=subs, name=[c[int(s)] if c is not None and s.isdigit() else s for s in subs])).to_csv(out / "names.csv", index=False)
    n = pd.crosstab(sub[ours], donor[ours]); ok = n > K; pd.DataFrame(dict(subclass=np.array(subs)[n.index], donors=(n > 0).sum(1).values, donors_kept=ok.sum(1).values, nuclei=n.sum(1).values, nuclei_kept=n.where(ok, 0).sum(1).values)).to_csv(out / "count.csv", index=False)
lo, hi = np.linspace(0, len(o), B + 1).astype(int)[b:b + 2]; rows, who = [], []
for s in range(lo, hi, 5000):
    i = np.flatnonzero(m[s:min(s + 5000, hi)])
    if len(i): rows.append(sp.csr_matrix(L[s:min(s + 5000, hi)])[i].astype("f4")); who.append(np.c_[s + i, sub[s + i], donor[s + i]])
if rows: x = sp.vstack(rows).tocsr(); assert np.allclose(x.data, np.round(x.data)), "not raw counts"; sp.save_npz(out / f"x{b}.npz", x); np.save(out / f"who{b}.npy", np.vstack(who))
print("block", b, "done")
