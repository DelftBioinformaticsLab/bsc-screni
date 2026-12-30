"""python summary.py READ OUT   Totals per cell type, no donors."""
import sys
from pathlib import Path

import pandas as pd

pd.set_option("display.width", 250); c = pd.read_csv(Path(sys.argv[1]) / "count.csv"); print("1. All our donors: what more than 100 nuclei per donor and cell type keeps"); c["% of nuclei kept"] = (c.nuclei_kept / c.nuclei * 100).round(1); print(c.to_string(index=False)); print("total", c.nuclei_kept.sum(), "of", c.nuclei.sum(), "nuclei")
d = pd.concat([pd.read_csv(f) for f in sorted(Path(sys.argv[2]).glob("table_*.csv"))]).sort_values("subclass"); d["kscreni_core_s"] = d.get("kscreni_core_s"); print("\n2. Pilot networks"); print(d[["subclass", "donors", "skipped", "nuclei", "genes", "tfs", "penalty", "rebuilt", "recipe_mb"]].round(1).to_string(index=False))
print("\n3. Core-seconds per nucleus"); print(d[["subclass", "ridge_core_s", "kscreni_core_s"]].round(3).to_string(index=False)); m = d.merge(c, on="subclass", suffixes=("", "_all")); m = m.dropna(subset=["kscreni_core_s"]); print("core-hours for all donors: ridge", round((m.ridge_core_s * m.nuclei_kept).sum() / 3600, 1), ", plain kScReNI", round((m.kscreni_core_s * m.nuclei_kept).sum() / 3600), "; recipes, GB:", round((m.recipe_mb / m.nuclei * m.nuclei_kept).sum() / 1e3, 1))
print("\n4. Do donors agree on a TF's 50 strongest targets? Share in common, mean over TFs and donor pairs. other_tf: compared with a different TF of the other donor; same_sign: of a TF's 50 strongest"); print(d[["subclass", "own_tf", "other_tf", "chance", "same_sign"]].round(3).to_string(index=False))
