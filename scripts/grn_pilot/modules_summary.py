"""python modules_summary.py READ OUT   Pooled tables, no donors."""
import sys
from pathlib import Path

import pandas as pd

pd.set_option("display.width", 250); d = pd.concat([pd.read_csv(f) for f in sorted(Path(sys.argv[2]).glob("stability_*.csv"))]).merge(pd.read_csv(Path(sys.argv[1]) / "names.csv")[["number", "name"]], on="number"); c = ["own", "chance", "found", "profile_r", "other_r", "csi_r", "module_ari"]
print("1. Two groups of donors without overlap: does the average network agree? Mean over", d.number.nunique(), "cell types\n   own: share of a TF's 50 strongest targets in common; found: share of TFs whose most similar TF in the other group is itself; module_ari: 1 = same modules, 0 = chance"); print(d[d.per_group.isin([1, 3, 6]) | d.half].assign(per_group=lambda x: x.per_group.where(~x.half, "half")).groupby(["networks", "per_group"])[c].mean().round(3).to_string())
for k in ("mean", "whole"): print(f"\n2. Per cell type, half against half, {k}"); print(d[d.half & (d.networks == k)][["name", "donors", *c, "modules", "largest"]].round(3).to_string(index=False))
