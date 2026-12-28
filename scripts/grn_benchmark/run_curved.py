"""Straight against curved effects: correlation, ridge, signed and unsigned forest. python run_curved.py SIM.npz K OUTDIR"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from change import G, P, corr, lognorm, neighbours, ridge, score
from signed_forest import signed_forest

f, k, out = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]); o = dict(np.load(f)); jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", 4)); rows = []


def each(fn, z, nn):
    return np.concatenate(Parallel(jobs)(delayed(lambda q: np.stack([fn(z[i]) for i in q]).astype("f4"))(q) for q in np.array_split(nn, jobs * 2)))


def forests(z, nn):
    a = [[w.astype("f4") for w in signed_forest(z, nn[i:i + 500], np.arange(P), 100, 10, 5, 99, 1, 42, np.arange(i, min(i + 500, len(nn))), np.arange(P, P + G))] for i in range(0, len(nn), 500)]
    return [np.concatenate(w) for w in zip(*a)]


for name, z in (("observed", lognorm(o)), ("clean", o["clean"].astype(float))):
    q = neighbours(z, o["donor"], k); z = np.ascontiguousarray(z[:, :P + G]); s, u = forests(z, q)
    for m, W in (("correlation", each(corr, z, q)), ("ridge", each(ridge, z, q)), ("signed forest", s), ("unsigned forest", u)):
        rows.append(dict(sim=f.stem, k=k, data=name, method=m, **score(W, o)))
out.mkdir(exist_ok=True, parents=True); pd.DataFrame(rows).to_csv(out / f"{f.stem}_k{k}.csv", index=False)
