"""Sensitivity and held-out summary over the runs in output/depth/sensitivity.

For every variant (one setting changed from the baseline), on cells that
pass the quality rule (quality.py):
  * sections with a depth;
  * agreement with SEA-AD's strip (Spearman, median abs error, bias), on
    all donors and on a tune / test split of donors;
  * median depth per subclass, and the largest and mean shift against the
    baseline;
  * the same strip numbers on the sections where the baseline's Otsu cut-off
    sat at its 0.3 floor (relevant to thrmin_*).
Held-out: the variant with the lowest strip error on the tune donors is
picked, and its error on the test donors is set against the baseline's.

Writes <root>/sensitivity_summary.json and .csv, pooled numbers only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
from quality import quality_flags, summary as qsummary  # noqa: E402

LAYERS = ["L1", "L2/3", "L4", "L5", "L6"]
SUBS = ["L2/3 IT", "L4 IT", "L5 IT", "L6 IT", "L6 CT", "L6b", "Sst", "Pvalb", "Vip", "Lamp5",
        "Astrocyte", "Oligodendrocyte", "Microglia-PVM"]
COLS = ["merfish_cell", "section", "Donor ID", "Subclass", "Layer annotation", "Normalized depth from pia",
        "depth_laplace", "in_wm", "Number of spots", "Supertype confidence"]


def strip(c: pd.DataFrame) -> dict:
    s = c[c["Layer annotation"].isin(LAYERS)].dropna(subset=["depth_laplace", "Normalized depth from pia"])
    if len(s) < 100:
        return {"n": int(len(s))}
    e = s["depth_laplace"] - s["Normalized depth from pia"]
    return {"n": int(len(s)), "spearman": float(spearmanr(s["depth_laplace"], s["Normalized depth from pia"])[0]),
            "mae": float(e.abs().median()), "bias": float(e.median())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("output/depth/sensitivity"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    names = [l.split("\t")[0] for l in Path("config/depth_sensitivity_variants.tsv").read_text().splitlines()
             if l and not l.startswith("#")]
    base_secs = pd.read_csv(a.root / "base" / "sections.csv")
    floor_secs = set(base_secs.loc[np.isclose(base_secs["wm_thr"], 0.3), "section"])
    donors = sorted(base_secs["donor"].unique())
    rng = np.random.default_rng(a.seed)
    tune = set(rng.choice(donors, size=len(donors) // 2, replace=False))
    res, med = {}, {}
    for n in names:
        f = a.root / n / "cells.csv.gz"
        if not f.exists():
            res[n] = {"missing": True}
            continue
        c = pd.read_csv(f, usecols=COLS, index_col="merfish_cell")
        q = quality_flags(c)
        if n == "base":
            res["quality_rule"] = qsummary(q)
            res["base_without_quality_rule"] = strip(c)
        c = q[q["q_ok"]]
        cx = c[~c["in_wm"].astype(bool)]
        med[n] = cx.groupby("Subclass")["depth_laplace"].median().reindex(SUBS)
        res[n] = {"sections_with_depth": int(c.loc[c["depth_laplace"].notna(), "section"].nunique()),
                  "strip_all": strip(c), "strip_tune": strip(c[c["Donor ID"].isin(tune)]),
                  "strip_test": strip(c[~c["Donor ID"].isin(tune)]),
                  "strip_floor_sections": strip(c[c["section"].isin(floor_secs)])}
    rows = []
    for n in med:
        d = (med[n] - med["base"]).abs()
        res[n]["median_shift_max"] = float(d.max())
        res[n]["median_shift_mean"] = float(d.mean())
        res[n]["subclass_medians"] = {k: (None if pd.isna(v) else round(float(v), 4)) for k, v in med[n].items()}
        r = res[n]
        rows.append({"variant": n, "sections": r["sections_with_depth"], **{f"strip_{k}": r["strip_all"].get(k) for k in ("spearman", "mae", "bias")},
                     "floor_mae": r["strip_floor_sections"].get("mae"), "shift_max": r["median_shift_max"],
                     "shift_mean": r["median_shift_mean"], "tune_mae": r["strip_tune"].get("mae"), "test_mae": r["strip_test"].get("mae")})
    tab = pd.DataFrame(rows).set_index("variant")
    best = tab["tune_mae"].idxmin()
    res["heldout"] = {"donors_tune": len(tune), "donors_test": len(donors) - len(tune),
                      "picked_on_tune": best, "test_mae_picked": float(tab.loc[best, "test_mae"]),
                      "test_mae_base": float(tab.loc["base", "test_mae"]),
                      "floor_sections": len(floor_secs)}
    tab.round(4).to_csv(a.root / "sensitivity_summary.csv")
    (a.root / "sensitivity_summary.json").write_text(json.dumps(res, indent=2))
    print(tab.round(4).to_string())
    print(json.dumps({k: res[k] for k in ("quality_rule", "base_without_quality_rule", "heldout")}, indent=2))


if __name__ == "__main__":
    main()
