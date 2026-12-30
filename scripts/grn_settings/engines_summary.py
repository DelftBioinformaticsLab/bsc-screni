"""Pooled tables of engines.py: python engines_summary.py OUT"""
import sys
from pathlib import Path

import pandas as pd

pd.set_option("display.width", 200); d = pd.concat([pd.read_csv(f) for f in sorted(Path(sys.argv[1]).glob("engines_*.csv"))]); d["regulators"] = d.regulators.fillna(""); print("subclasses:", d.subclass.nunique())
for kind, t in (("all", "1. Error removed compared with the donor's average, in % (higher is better), mean over subclasses"), ("with kScReNI", "3. Same, on the smaller set of cells and genes that plain kScReNI also did")):
    a = d[d.kind == kind]
    if a.empty: continue
    print("\n" + t); print(a.pivot_table(index=["engine", "regulators"], columns="k", values="gain").round(2).to_string()); s = a[a.engine != "average"].groupby(["engine", "regulators", "k"]).over_average.agg(["mean", "sem", lambda x: (x > 0).mean() * 100]); s.columns = ["over the neighbours' average", "se", "% of subclasses above 0"]
    print("\n   Compared with the neighbours' average at the same k"); print(s.round(2).to_string())
    if kind == "all": p = d[d.kind == "penalty"]; print("\n2. Penalty chosen: median over subclasses, and how often ridge used no regulators at all (%)"); print(p.assign(none=p.none * 100).groupby(["engine", "regulators", "k"])[["median_penalty", "none"]].median().round(1).to_string())
    if kind == "all":
        for r in ("Lambert", "SCENIC"):
            q = a[(a.engine == "ridge, one") & (a.regulators == r)].pivot_table(index="subclass", columns="k", values="gain"); b = q.mean().idxmax(); print(f"\n   One shared penalty, {r}: best k is {b}. Every k minus the best, per subclass")
            print(pd.DataFrame({"mean": (q.sub(q[b], axis=0)).mean(), "se": (q.sub(q[b], axis=0)).sem(), "subclasses better than the best k": q.gt(q[b], axis=0).sum()}).round(3).to_string())
            o = q - a[(a.engine == "ridge, own") & (a.regulators == r)].pivot_table(index="subclass", columns="k", values="gain"); print("   Shared minus separate penalties"); print(pd.DataFrame({"mean": o.mean(), "se": o.sem(), "subclasses above 0": (o > 0).sum()}).round(3).to_string())
f = Path(sys.argv[1]) / "lambert_not_in_data.txt"
if f.exists(): print("\nLambert TFs whose name is not in the data:", len(f.read_text().split()), "\n" + f.read_text())
