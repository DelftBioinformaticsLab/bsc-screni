"""python ks_summary.py OUT   Pooled tables, no donors. Within a table every k uses the same cell types."""
import sys
from pathlib import Path

import pandas as pd

pd.set_option("display.width", 220); o = Path(sys.argv[1]); d = pd.concat([pd.read_csv(f, dtype={"k": str}) for f in o.glob("ks_*.csv")]); u = d.drop_duplicates("number"); print("cell types:", len(u), "| nuclei per half:", u.half.value_counts().to_dict(), "| donors per type:", u.donors.min(), "to", u.donors.max())
K = [str(k) for k in sorted(d.k[d.k != "all"].astype(int).unique())] + ["all"]
for name, ks in ((f"every k up to {K[1]}", K[:2] + K[-1:]), (f"every k up to {K[-2]}", K)):
    full = d[d.k.isin(ks)].groupby("number").k.nunique(); s = d[d.number.isin(full[full == len(ks)].index) & d.k.isin(ks)]
    if len(s): print(f"\n1. {name}, {s.number.nunique()} cell types"); t = s.groupby(["pair", "k"])[["own", "other", "chance", "profile_r", "same_sign"]].mean().reindex(pd.MultiIndex.from_product([["same donor", "different donors"], ks])); print(t.round(4).to_string())
f = list(o.glob("one_*.csv"))
if f:
    e = pd.concat(map(pd.read_csv, f)); m = e.groupby("number").k.nunique(); e = e[e.number.isin(m[m == m.max()].index)]; print(f"\n2. One nucleus, two separate sets of neighbours, {e.number.nunique()} cell types (difference from the donor's average, correlation). Above random_sets = the nucleus's own difference comes back"); print(e.groupby("k")[["same_nucleus", "random_sets", "other_nucleus", "whole_network"]].mean().round(4).to_string())
