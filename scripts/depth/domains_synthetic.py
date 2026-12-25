"""Check of domains_boundaries on made-up tissue with known pia and WM border:
two banks of cortex around a sulcus whose layer 1 touch, with scattered
neurons in the sulcus, and one cut side. Prints the depth error per case."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import cortical_depth as cd  # noqa: E402
import domains_boundaries as db  # noqa: E402

MIX = {"L1": {"Astrocyte": .5, "VLMC": .15, "Lamp5": .15, "Oligodendrocyte": .1, "L2/3 IT": .02},
       "L2/3": {"L2/3 IT": .5, "Astrocyte": .2, "Vip": .1, "Oligodendrocyte": .1},
       "L5": {"L5 IT": .4, "L4 IT": .1, "Astrocyte": .2, "Pvalb": .1, "Oligodendrocyte": .2},
       "L6": {"L6 CT": .4, "L6b": .05, "Astrocyte": .2, "Oligodendrocyte": .3},
       "WM": {"Oligodendrocyte": .75, "Astrocyte": .2, "L6b": .01}}
EXC = {"L2/3 IT", "L5 IT", "L4 IT", "L6 CT", "L6b"}


def section(rng, stray=0.0, thick=2500.0, wm=1000.0, width=5000.0, n_per_mm2=900):
    """Banks mirrored around y = thick + wm; pia is the midline."""
    H = 2 * (thick + wm)
    n = int(n_per_mm2 * H * width / 1e6)
    y, x = rng.uniform(0, H, n), rng.uniform(0, width, n)
    depth = np.abs(y - H / 2) / thick          # 0 at the midline, >1 = WM
    lay = np.select([depth < .12, depth < .4, depth < .7, depth < 1], ["L1", "L2/3", "L5", "L6"], "WM")
    sub = np.empty(n, object)
    for k, m in MIX.items():
        w = np.array(list(m.values()))
        i = lay == k
        sub[i] = rng.choice(list(m), size=i.sum(), p=w / w.sum())
    s = (lay == "L1") & (rng.random(n) < stray)
    sub[s] = "L2/3 IT"
    c = pd.DataFrame({"x": x, "y": y, "Subclass": sub, "true": np.minimum(depth, 1)})
    c["Class"] = np.where(c["Subclass"].isin(EXC), cd.EXCIT, "other")
    return c


def main():
    px, d, rules = 25.0, dict(db.DOM, k=8), cd.boundaries
    subs = sorted({s for m in MIX.values() for s in m})
    train = [section(np.random.default_rng(s)) for s in range(3)]
    X, W, R = [], [], []
    for c in train:
        _, t, F, w, r = db.features(c, subs, px, cd.DEFAULTS, d)
        X.append(F[t]); W.append(w[t]); R.append(r[t])
    X, W, R = map(np.concatenate, (X, W, R))
    cen = db.fit(X, d["k"])
    lab = ((X[:, None] - cen[None]) ** 2).sum(-1).argmin(1)
    names = db.name_domains(np.stack([W[lab == k].mean(0) for k in range(d["k"])]),
                            np.array([R[lab == k].mean() for k in range(d["k"])]), subs, EXC)
    model = dict(d=d, subclasses=subs, centres=cen, names=names)
    for stray in (0.0, 0.1, 0.2):
        c = section(np.random.default_rng(99), stray)
        for nm, f in (("rules", rules), ("domains", lambda a, b, p: db.boundaries(a, b, p, model))):
            cd.boundaries = f
            dep, _, g, _ = cd.section_depth(c, px, cd.DEFAULTS)
            m = c["true"] < 1
            e = (dep["depth_laplace"] - c["true"])[m]
            print(f"stray {stray:.1f} {nm:8s} covered {e.notna().mean():.3f} median error {e.abs().median():.3f} "
                  f"share off by >0.2 {(e.abs() > .2).mean():.3f}")


if __name__ == "__main__":
    main()
