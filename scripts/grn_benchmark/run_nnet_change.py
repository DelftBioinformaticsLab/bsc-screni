"""NeighbourNet on one simulation at one k. python run_nnet_change.py SIM.npz K OUTDIR [more]"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from change import G, P, lognorm, score, shuffle

f, k, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]); o = dict(np.load(f)); obs = lognorm(o); rows = []
data = [("observed", obs), ("shuffled", shuffle(obs, o["donor"], o["depth"]))] + ([("clean", o["clean"] - o["clean"].min())] if len(sys.argv) > 4 else [])
for name, z in data:
    with tempfile.TemporaryDirectory() as t:
        t = f"{t}/x"; z.astype("<f4").tofile(t + ".z"); o["donor"].astype("<i4").tofile(t + ".donor"); Path(t + ".dim").write_text(f"{z.shape[0]} {z.shape[1]} {P} {G}")
        subprocess.run(["Rscript", str(Path(__file__).with_name("nnet_change.R")), t, k], check=True, stdout=subprocess.DEVNULL)
        W = np.fromfile(t + ".w", "<f4").reshape(len(z), P, G)
    rows.append(dict(sim=f.stem, k=int(k), data=name, method="NeighbourNet", **score(W, o)))
out.mkdir(exist_ok=True, parents=True); pd.DataFrame(rows).to_csv(out / f"{f.stem}_k{k}_nnet.csv", index=False)
