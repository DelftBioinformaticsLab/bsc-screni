"""The group's own kScReNI port (infer_kscreni.py, unchanged, default knn = 20) on one simulation. All cells are inferred, the scored ones kept."""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, sys.argv[1])
from common import load, score  # noqa: E402
from infer_kscreni import infer_kScReNI_sc_networks  # noqa: E402

sim, counts, out = Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
if __name__ == "__main__":
    x, reg, cells, truth = load(sim, counts)
    names = [f"c{i}" for i in range(len(x))]
    t = time.time()
    nets = infer_kScReNI_sc_networks(pd.DataFrame(x.T, index=[f"g{i}" for i in range(x.shape[1])], columns=names), nthread=16)
    w = np.stack([nets[names[c]][reg] for c in cells])     # rows regulators, columns targets
    row = dict(sim=sim.name, counts=counts, k=20, method="pyscreni_kscreni", cells=len(cells),
               cpu_s_per_cell=(time.time() - t) * 15 / len(x), **score(w, truth, reg))
    print(row)
    pd.DataFrame([row]).to_csv(out / f"{sim.name}_{counts}_pyscreni.csv", index=False)
