"""Pooled tables over subclasses: python summary.py OUT. Applies the rules in README.md."""
import sys
from pathlib import Path

import pandas as pd

pd.set_option("display.width", 200); o = Path(sys.argv[1]); read = lambda n: pd.concat([pd.read_csv(f) for f in sorted(o.glob(n + "_*.csv"))])
c, n, r = read("counts"), read("neighbours"), read("regulators"); print("subclasses:", n.subclass.nunique())
print("\n1. Genes and TFs left per cut-off, median (lowest to highest subclass)")
print(c.groupby("cutoff")[["genes", "lambert", "scenic"]].agg(lambda x: f"{x.median():.0f} ({x.min()} to {x.max()})").to_string())
real = n[n.hvg != "random 2000"].copy(); real["hvg"] = real.hvg.astype(int); n["share"] = n.gain / n.subclass.map(real.groupby("subclass").gain.max()) * 100
t = n.pivot_table(index=["hvg", "pcs", "k"], columns="subclass", values="share"); m = t.mean(1); best = m.drop("random 2000", errors="ignore").idxmax(); d = t.sub(t.loc[best]); se = d.std(axis=1, ddof=1) / t.shape[1]**.5
print("\n2. Predicting hidden counts, % of each subclass's best setting, mean over subclasses. Best:", best)
for k in ("hvg", "pcs", "k"):
    i = [x for x in m.index if all(x[j] == best[j] for j, y in enumerate(("hvg", "pcs", "k")) if y != k)]; print(pd.DataFrame({"% of best": m[i], "difference": d.mean(axis=1)[i], "se": se[i]}).round(2).to_string())
print("\n   Gain over the donor mean at the best setting, per detection rate (gain / standard error over donors; above 2 is clear), median and share of subclasses above 2")
b = real[(real.hvg == int(best[0])) & (real.pcs == best[1]) & (real.k == best[2])]
for i, w in enumerate(("1-2%", "2-5%", "5-10%", "10-20%", "20-50%", "50%+")): z = b[f"bin{i}"] / b[f"bin{i}_se"]; print(f"   {w:>7}: {z.median():6.1f}  {(z > 2).mean():.0%}")
print("\n3. Ridge: error removed compared with the neighbours' mean, in %, mean over subclasses (genes seen in 5%+ of cells)")
a = r[r["bin"].astype(str) == "5%+"]; print((a.pivot_table(index="regulators", columns="k", values="gain") * 100).round(2).to_string()); print("   minus Lambert, with standard error over subclasses")
v = a[a.regulators != "lambert"].groupby(["regulators", "k"]).vs_lambert.agg(["mean", "sem"]) * 100; print(v.round(2).to_string())
