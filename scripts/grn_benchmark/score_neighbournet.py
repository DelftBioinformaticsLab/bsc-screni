import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import load, score

sim, counts, k, f, out = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5])
x, reg, cells, truth = load(sim, counts)
w = np.fromfile(f, np.float32).reshape(len(cells), x.shape[1], len(reg)).transpose(0, 2, 1)
sec, npc = map(float, Path(str(f) + ".info").read_text().split())
row = dict(sim=sim.name, counts=counts, k=k, method="neighbournet", cells=len(cells), cpu_s_per_cell=sec / len(cells), **score(w, truth, reg), pcs=int(npc))
print(row)
out.mkdir(parents=True, exist_ok=True)
pd.DataFrame([row]).to_csv(out / f"{sim.name}_{counts}_nnet_k{k}.csv", index=False)
