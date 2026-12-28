"""Are activation and repression told apart once cells are averaged? python sign_check.py DATA SIM K"""
import sys
from pathlib import Path

import numpy as np

from common import load, lognorm, neighbours
from run_methods import corr, ridge
from signed_forest import signed_forest

for c in ("true", "observed"):
    x, reg, cells, T = load(Path(sys.argv[1]) / sys.argv[2], c); z = lognorm(x); k = int(sys.argv[3]); nn = neighbours(x, cells, k); t = T.mean(0)
    S, _ = signed_forest(z, nn, reg, 200, int(np.sqrt(len(reg))), 5, 99, 1, 1)
    for m, w in {"forest": S.mean(0), "pearson": np.mean([corr(z[i], reg) for i in nn], 0), "ridge": np.mean([ridge(z[i], reg)[0] for i in nn], 0), "pearson all cells": corr(z, reg)}.items():
        print(sys.argv[2], c, k, f"{m:18s} share given a plus: true activators {(w[t > 0] > 0).mean():.2f}, true repressors {(w[t < 0] > 0).mean():.2f} (n={(t < 0).sum()})")
