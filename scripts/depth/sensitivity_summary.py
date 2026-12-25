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
    ap.add_argument("--variants", nargs="*", help="variant dirs under --root (default: the rows of config/depth_sensitivity_variants.tsv); the first is the reference")
    ap.add_argument("--review", type=Path, help="Duco's section review CSV (section = 01..66 as in the all-sections figure)")
    ap.add_argument("--review-run", type=Path, default=Path("output/depth/run_v6"),
                    help="run whose sorted neuron sections define the 01..66 numbering")
    a = ap.parse_args()
    names = a.variants or [l.split("\t")[0] for l in Path("config/depth_sensitivity_variants.tsv").read_text().splitlines()
             if l and not l.startswith("#")]
    ref = names[0]
    base_secs = pd.read_csv(a.root / ref / "sections.csv")
    floor_secs = set(base_secs.loc[np.isclose(base_secs["wm_thr"], 0.3), "section"])
    donors = sorted(base_secs["donor"].unique())
    rng = np.random.default_rng(a.seed)
    tune = set(rng.choice(donors, size=len(donors) // 2, replace=False))
    flagged = set()
    if a.review:
        rv = pd.read_csv(a.review, dtype={"section": str})
        rc = pd.read_csv(a.review_run / "cells.csv.gz", usecols=["section", "Subclass", "depth_norm"])
        neur = ["L2/3 IT", "L4 IT", "L5 IT", "L5 ET", "L5/6 NP", "L6 IT", "L6 IT Car3", "L6 CT", "L6b", "Lamp5",
                "Lamp5 Lhx6", "Sncg", "Vip", "Pax6", "Chandelier", "Pvalb", "Sst", "Sst Chodl"]
        order = sorted(rc.loc[rc["Subclass"].isin(neur) & rc["depth_norm"].notna(), "section"].unique())
        num = {f"{k:02d}": s_ for k, s_ in enumerate(order, start=1)}
        flagged = {num[x] for x in rv.loc[rv["status"] == "issue", "section"] if x in num}
        sec_donor = base_secs.set_index("section")["donor"]
    res, med = {}, {}
    for n in names:
        f = a.root / n / "cells.csv.gz"
        if not f.exists():
            res[n] = {"missing": True}
            continue
        c = pd.read_csv(f, usecols=COLS, index_col="merfish_cell")
        q = quality_flags(c)
        if n == ref:
            res["quality_rule"] = qsummary(q)
            res["base_without_quality_rule"] = strip(c)
        c = q[q["q_ok"]]
        cx = c[~c["in_wm"].astype(bool)]
        med[n] = cx.groupby("Subclass")["depth_laplace"].median().reindex(SUBS)
        res[n] = {"sections_with_depth": int(c.loc[c["depth_laplace"].notna(), "section"].nunique()),
                  "strip_all": strip(c), "strip_tune": strip(c[c["Donor ID"].isin(tune)]),
                  "strip_test": strip(c[~c["Donor ID"].isin(tune)]),
                  "strip_floor_sections": strip(c[c["section"].isin(floor_secs)])}
        if flagged:
            res[n]["strip_flagged"] = strip(c[c["section"].isin(flagged)])
            res[n]["strip_good"] = strip(c[~c["section"].isin(flagged)])
    rows = []
    for n in med:
        d = (med[n] - med[ref]).abs()
        res[n]["median_shift_max"] = float(d.max())
        res[n]["median_shift_mean"] = float(d.mean())
        res[n]["subclass_medians"] = {k: (None if pd.isna(v) else round(float(v), 4)) for k, v in med[n].items()}
        r = res[n]
        rows.append({"variant": n, "sections": r["sections_with_depth"], **{f"strip_{k}": r["strip_all"].get(k) for k in ("spearman", "mae", "bias")},
                     "floor_mae": r["strip_floor_sections"].get("mae"),
                     "flagged_mae": r.get("strip_flagged", {}).get("mae"), "good_mae": r.get("strip_good", {}).get("mae"), "shift_max": r["median_shift_max"],
                     "shift_mean": r["median_shift_mean"], "tune_mae": r["strip_tune"].get("mae"), "test_mae": r["strip_test"].get("mae")})
    tab = pd.DataFrame(rows).set_index("variant")
    best = tab["tune_mae"].idxmin()
    res["heldout"] = {"donors_tune": len(tune), "donors_test": len(donors) - len(tune),
                      "picked_on_tune": best, "test_mae_picked": float(tab.loc[best, "test_mae"]),
                      "test_mae_reference": float(tab.loc[ref, "test_mae"]),
                      "floor_sections": len(floor_secs)}
    if flagged:
        res["heldout"]["flagged_sections"] = len(flagged)
        res["heldout"]["flagged_in_test_donors"] = int(sum(sec_donor.get(x) not in tune for x in flagged))
    tab.round(4).to_csv(a.root / "sensitivity_summary.csv")
    (a.root / "sensitivity_summary.json").write_text(json.dumps(res, indent=2))
    print(tab.round(4).to_string())
    print(json.dumps({k: res[k] for k in ("quality_rule", "base_without_quality_rule", "heldout")}, indent=2))


if __name__ == "__main__":
    main()
