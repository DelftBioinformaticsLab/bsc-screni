"""How ridge chooses its penalty, and plain kScReNI, on simulated changing links. python run_penalty.py SIM.npz K OUTDIR ridge|kscreni
ridge: own (each cell and gene alone, as before), cell (one per cell), gene (one per gene over many cells), one (one for all), and fixed penalties.
kscreni: as published: raw counts, all genes as predictors, 100 full-size trees, sqrt(genes) per split, no signs."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from change import G, P, group_score, lognorm, neighbours, score, std

AL = np.logspace(-1, 6, 15); f, k, out, what = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]; o = dict(np.load(f)); jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", 4)); rows = []


def parts(x):
    x = std(x); Y = x[:, P:P + G]; U, s, V = np.linalg.svd(x[:, :P], full_matrices=False); return Y, U, s, V, U.T @ Y


def errors(x):
    """Leave-one-out error per penalty and gene."""
    Y, U, s, V, UY = parts(x); E = np.empty((len(AL), G))
    for i, a in enumerate(AL):
        q = s**2 / (s**2 + a); h = U**2 @ q + 1 / len(x); E[i] = (((Y - U @ (q[:, None] * UY)) / (1 - np.minimum(h, 1 - 1e-9))[:, None])**2).mean(0)
    return E


def weights(x, a):
    Y, U, s, V, UY = parts(x); return (V.T @ (s[:, None] / (s[:, None]**2 + a) * UY)).astype("f4")


def many(fn, q): return np.concatenate(Parallel(jobs)(delayed(lambda c: np.stack([fn(i) for i in c]))(c) for c in np.array_split(q, jobs * 2)))


def add(m, W): rows.append(dict(sim=f.stem, k=k, method=m, **score(W, o), **(group_score(W, o) if "group" in f.stem else {}))); print(m, round(rows[-1]["hit"], 3), rows[-1].get("group_hit"), flush=True)


z = lognorm(o); q = neighbours(z, o["donor"], k)
if what == "ridge":
    z = np.ascontiguousarray(z[:, :P + G]); E = many(lambda i: errors(z[i]).astype("f4"), q); s = E[np.random.default_rng(20051006).permutation(len(E))[:2000]].astype(float)
    own, cell, gene, one = AL[E.argmin(1)], AL[E.mean(2).argmin(1)], AL[s.mean(0).argmin(0)], AL[s.mean((0, 2)).argmin()]; print("median penalty: own", np.median(own), "cell", np.median(cell), "gene", np.median(gene), "one", one)
    for m, a in (("own", own), ("cell", np.repeat(cell[:, None], G, 1)), ("gene", np.repeat(gene[None], len(q), 0)), ("one", np.full((len(q), G), one)), *((f"fixed {v:g}", np.full((len(q), G), v)) for v in (10., 100., 1e3, 1e4, 1e6))):
        add(m, np.concatenate(Parallel(jobs)(delayed(lambda c: np.stack([weights(z[q[i]], a[i]) for i in c]))(c) for c in np.array_split(np.arange(len(q)), jobs * 2))))
else:
    from signed_forest import signed_forest
    x = o["counts"].astype(float); r = np.arange(x.shape[1]); tg = np.arange(P, P + G)
    add("plain kScReNI", np.concatenate([signed_forest(x, q[i:i + 200], r, 100, int(len(r)**.5), 1, 99, 1, 42, np.arange(i, min(i + 200, len(q))), tg)[1][:, :P].astype("f4") for i in range(0, len(q), 200)]))
out.mkdir(parents=True, exist_ok=True); pd.DataFrame(rows).to_csv(out / f"{f.stem}_k{k}_{what}.csv", index=False)
