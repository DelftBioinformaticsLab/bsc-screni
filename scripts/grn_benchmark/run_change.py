"""One simulation at one k, all methods except NeighbourNet. python run_change.py SIM.npz K OUTDIR [more]  (more: also clean data and 500 trees)"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from change import G, P, corr, lasso_all, lognorm, neighbours, ridge, score, shuffle
from signed_forest import signed_forest

f, k, out, more = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]), len(sys.argv) > 4
o = dict(np.load(f)); jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", 4)); rows = []; reg = np.arange(P); tg = np.arange(P, P + G)
obs = lognorm(o); nn = neighbours(obs, o["donor"], k)


def each(fn, z, nn):
    return np.concatenate(Parallel(jobs)(delayed(lambda q: np.stack([fn(z[i]) for i in q]).astype("f4"))(q) for q in np.array_split(nn, jobs * 2)))


def forest(z, nn, trees):  # in parts, to keep only float32
    return np.concatenate([signed_forest(z, nn[a:a + 500], reg, trees, 10, 5, 99, 1, 42, np.arange(a, min(a + 500, len(nn))), tg)[0].astype("f4") for a in range(0, len(nn), 500)])


data = [("observed", obs, nn), ("shuffled", shuffle(obs, o["donor"], o["depth"]), nn)]
if more:
    data.append(("clean", o["clean"].astype(float), neighbours(o["clean"], o["donor"], k)))
for name, z, q in data:
    z = np.ascontiguousarray(z[:, :P + G]); m = {"correlation": lambda: each(corr, z, q), "ridge": lambda: each(ridge, z, q), "lasso": lambda: lasso_all(z, q), "signed forest": lambda: forest(z, q, 100)}
    if more and name == "observed":
        m["signed forest 500"] = lambda: forest(z, q, 500)
    for a, fn in m.items():
        t = time.time(); W = fn(); t = time.time() - t
        rows.append(dict(sim=f.stem, k=k, used_k=q.shape[1] - 1, data=name, method=a, cpu_s_per_cell=t * jobs / len(q), **score(W, o))); print(a, name, round(t), flush=True)
out.mkdir(exist_ok=True, parents=True); pd.DataFrame(rows).to_csv(out / f"{f.stem}_k{k}.csv", index=False)
