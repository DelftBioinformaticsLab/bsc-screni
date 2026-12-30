"""python one_summary.py OUT   Pooled, no donors."""
import sys
from pathlib import Path

import pandas as pd

e = pd.concat(map(pd.read_csv, Path(sys.argv[1]).glob("one2_*.csv"))); e["own"] = e.same_nucleus - e.other_nucleus; c = ["same_nucleus", "other_nucleus", "average_network", "own"]
n = e.groupby("number").k.nunique()
for name, s in (("all cell types (differs per k)", e), ("cell types with every k", e[e.number.isin(n[n == e.k.nunique()].index)])):
    if len(s): print("\n" + name); t = s.groupby("k")[c].mean().round(4); t["above_0"] = s.groupby("k").own.apply(lambda x: f"{(x > 0).sum()} of {len(x)}"); print(t.to_string())
p = e.pivot(index="number", columns="k", values="own")
for k in p:
    if k != 100 and 100 in p: x = (p[k] - p[100]).dropna(); print("k", k, "better than 100 in", (x > 0).sum(), "of", len(x))
