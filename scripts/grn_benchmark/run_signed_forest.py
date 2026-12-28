"""Which change to the forest helps? One line per setting: python run_signed_forest.py DATA OUTDIR SIM K"""
import sys
import time
from pathlib import Path

import numba
import numpy as np
import pandas as pd

from common import load, lognorm, neighbours, score
from run_methods import corr, ridge
from signed_forest import signed_forest


def signs(w, t):
    """Of the true links that activate / repress: how many get the right sign? Missing (0) counts as wrong."""
    return dict(plus_right=float((w[t > 0] > 0).mean()), minus_right=float((w[t < 0] < 0).mean()))


def main():
    data, sims, ks = Path(sys.argv[1]), [sys.argv[3]], [int(sys.argv[4])]
    out = Path(sys.argv[2]) / f"{sims[0]}_k{ks[0]}.csv"; out.parent.mkdir(parents=True, exist_ok=True)
    rows, cores = [], numba.get_num_threads()
    for sim in sims:
        x, reg, cells, truth = load(data / sim, "observed")
        z = lognorm(x)
        q = int(np.sqrt(len(reg)))
        sets = [("normal", 100, 1, 99, 1), ("normal", 500, 1, 99, 1), ("normal", 2000, 1, 99, 1), ("normal", 500, 5, 99, 1), ("normal", 500, 1, 2, 1),
                ("extra", 500, 1, 99, 0), ("extra", 500, 5, 99, 0)]
        signed_forest(z, neighbours(x, cells[:2], 20), reg, 2, q, 1, 99, 1, 0)  # compile
        for k in ks:
            nn = neighbours(x, cells, k)
            for name, tr, leaf, dep, best in sets:
                if tr == 2000 and k not in (20, 50):
                    continue
                t = time.time(); S, U = signed_forest(z, nn, reg, tr, q, leaf, dep, best, 1); t = (time.time() - t) * cores
                for kind, w in (("unsigned", U), ("signed", S)):
                    rows.append(dict(sim=sim, k=k, split=name, trees=tr, min_leaf=leaf, depth=dep, weights=kind, cpu_s_per_cell=t / len(cells),
                                     **score(w, truth, reg), avg_auprc=score(w.mean(0)[None], truth[:1], reg)["auprc_ratio"], **signs(S, truth)))
            for name, f in (("pearson", lambda a: corr(a, reg)), ("ridge", lambda a: ridge(a, reg)[0])):
                w = np.stack([f(z[i]) for i in nn])
                rows.append(dict(sim=sim, k=k, split=name, weights="signed", **score(w, truth, reg), avg_auprc=score(w.mean(0)[None], truth[:1], reg)["auprc_ratio"], **signs(w, truth)))
            pd.DataFrame(rows).to_csv(out, index=False); print(sim, k, flush=True)


if __name__ == "__main__":
    main()
