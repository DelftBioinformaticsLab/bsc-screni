"""python improve_summary.py OUT   Pooled tables, no donors."""
import sys
from pathlib import Path

import pandas as pd

pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60); o = Path(sys.argv[1]); d = pd.concat([pd.read_csv(f) for f in o.glob("agree_*.csv")]); c = ["own", "other", "chance", "profile_r", "other_r", "same_sign"]; print("cell types:", d.number.nunique(), "\n1. Half of the donors against the other half")
for s in ("all", "seen in 20%+"): print("\n   genes:", s); print(d[d.genes == s].groupby(["donors_as", "networks"])[c].mean().round(3).to_string())
k = d[(d.genes == "all")].dropna(subset=["known"]); print("\n2. Known targets (CollecTRI), all donors: 0.5 is chance; the second column corrects for genes that are targets of everything"); t = k.groupby(["donors_as", "networks"]).agg(known=("known", "mean"), known_minus_other=("known_minus_other", "mean"), se=("known_minus_other", "sem"), above_0=("known_minus_other", lambda x: (x > 0).mean())); print(t.round(4).to_string())
p = pd.concat([pd.read_csv(f) for f in o.glob("predict_*.csv")]); print("\n3. Hidden nucleus: error removed compared with the neighbours' average, in %"); t = p.groupby(["regulators", "network"]).agg(gain=("gain", "mean"), se=("gain", "sem"), above_0=("gain", lambda x: (x > 0).mean()), factor=("factor", "median"), penalty=("penalty", "median")); print(t.round(3).to_string())
