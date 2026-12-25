"""Compare the depth methods of one run: equidistant vs Laplace vs µm from pia.

Reads <run>/cells.csv.gz (from cortical_depth.py) and writes only pooled
numbers, without section or donor ids, to <out>/compare_methods.json:

  * equidistant vs Laplace on all cortex cells: Spearman, median and p90/p99
    of |difference|, share of cells differing by more than 0.05 / 0.10;
  * each method vs SEA-AD's annotated strip (normalized depth for the two
    normalized methods, µm for depth_um): Spearman, median absolute error,
    median bias;
  * median depth per SEA-AD layer, per method;
  * the spread over sections of the per-section equidistant-vs-Laplace
    Spearman (quantiles only).

Usage:
    python scripts/depth/compare_methods.py --run output/depth/run_v3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

LAYERS = ["L1", "L2/3", "L4", "L5", "L6"]
EXC = ["L2/3 IT", "L4 IT", "L5 IT", "L6 IT", "L6 CT", "L6b"]
COLS = ["section", "Subclass", "depth_laplace", "depth_laplace_phi", "depth_distance", "depth_um", "Layer annotation",
        "Normalized depth from pia", "Depth from pia"]


def pair_stats(a: np.ndarray, b: np.ndarray) -> dict:
    ok = np.isfinite(a) & np.isfinite(b)
    d = np.abs(a[ok] - b[ok])
    return {"n": int(ok.sum()), "spearman": float(spearmanr(a[ok], b[ok])[0]),
            "abs_diff_median": float(np.median(d)), "abs_diff_p90": float(np.quantile(d, 0.9)),
            "abs_diff_p99": float(np.quantile(d, 0.99)),
            "share_diff_gt_0.05": float((d > 0.05).mean()), "share_diff_gt_0.10": float((d > 0.10).mean())}


def vs_truth(v: np.ndarray, truth: np.ndarray) -> dict:
    ok = np.isfinite(v) & np.isfinite(truth)
    e = v[ok] - truth[ok]
    return {"n": int(ok.sum()), "spearman": float(spearmanr(v[ok], truth[ok])[0]),
            "mae": float(np.median(np.abs(e))), "bias": float(np.median(e))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    out = args.out or args.run
    out.mkdir(parents=True, exist_ok=True)

    head = pd.read_csv(args.run / "cells.csv.gz", nrows=0).columns
    c = pd.read_csv(args.run / "cells.csv.gz", usecols=[x for x in COLS + ["curvature_per_mm"] if x in head])
    # cortex cells only: WM cells are 1 under both methods and would inflate agreement
    cortex = (c["depth_laplace"] < 1) | (c["depth_distance"] < 1)
    cx = c[cortex]
    res = {"n_cells": int(len(c)), "n_cortex_cells": int(cortex.sum()),
           "n_sections": int(c["section"].nunique()),
           "n_sections_with_both": int(cx.dropna(subset=["depth_laplace", "depth_distance"])["section"].nunique())}

    # streamline sanity: deep by the field but ~0 by the streamline length
    res["laplace_streamline_suspect"] = int(((cx["depth_laplace"] < 0.025) & (cx["depth_laplace_phi"] > 0.9)).sum())
    res["distance_vs_laplace"] = pair_stats(cx["depth_distance"].to_numpy(float), cx["depth_laplace"].to_numpy(float))

    per_sec = []
    for _, g in cx.groupby("section"):
        ok = g["depth_laplace"].notna() & g["depth_distance"].notna()
        if ok.sum() >= 100:
            per_sec.append(spearmanr(g.loc[ok, "depth_distance"], g.loc[ok, "depth_laplace"])[0])
    q = np.quantile(per_sec, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]) if per_sec else []
    res["per_section_spearman_quantiles"] = dict(zip(["min", "p10", "p25", "median", "p75", "p90", "max"],
                                                     map(float, q)))

    strip = c["Layer annotation"].isin(LAYERS)
    s = c[strip]
    tn = s["Normalized depth from pia"].to_numpy(float)
    res["vs_seaad_strip"] = {
        "distance": vs_truth(s["depth_distance"].to_numpy(float), tn),
        "laplace": vs_truth(s["depth_laplace"].to_numpy(float), tn),
        "depth_um_vs_seaad_um": vs_truth(s["depth_um"].to_numpy(float), s["Depth from pia"].to_numpy(float)),
    }
    res["layer_medians"] = {
        m: {L: float(s.loc[s["Layer annotation"] == L, col].median()) for L in LAYERS}
        for m, col in [("seaad", "Normalized depth from pia"), ("distance", "depth_distance"),
                       ("laplace", "depth_laplace")]
    }

    # Laminar sharpness inside vs outside SEA-AD's strip (the strip was picked
    # for minimal curvature, so it cannot show where the methods differ):
    # per section and excitatory subclass the IQR of depth, then the median
    # over sections. A depth that follows the layers keeps each subclass
    # tight, also in curved tissue outside the strip.
    cx2 = cx.assign(in_strip=cx["Layer annotation"].isin(LAYERS))
    sharp = {}
    for col, name in [("depth_laplace", "laplace"), ("depth_distance", "distance")]:
        sharp[name] = {}
        for where, d in [("in_strip", cx2[cx2["in_strip"]]), ("outside_strip", cx2[~cx2["in_strip"]])]:
            iqr = d[d["Subclass"].isin(EXC)].groupby(["section", "Subclass"])[col].agg(
                lambda v: float(np.subtract(*np.nanquantile(v, [0.75, 0.25]))) if v.notna().sum() >= 20 else np.nan)
            sharp[name][where] = {sc: float(iqr.xs(sc, level="Subclass").median())
                                  for sc in EXC if sc in iqr.index.get_level_values("Subclass")}
    res["subclass_iqr_median_over_sections"] = sharp
    # paired per section: outside-strip IQR, Laplace minus equidistant (negative = Laplace tighter)
    diffs = []
    d = cx2[~cx2["in_strip"] & cx2["Subclass"].isin(EXC)]
    for _, g in d.groupby(["section", "Subclass"]):
        if g["depth_laplace"].notna().sum() >= 20 and g["depth_distance"].notna().sum() >= 20:
            q = lambda v: np.subtract(*np.nanquantile(v, [0.75, 0.25]))
            diffs.append(q(g["depth_laplace"]) - q(g["depth_distance"]))
    diffs = np.array(diffs)
    res["outside_strip_iqr_laplace_minus_distance"] = {
        "n_section_subclass": int(len(diffs)), "median": float(np.median(diffs)),
        "share_laplace_tighter": float((diffs < 0).mean())}

    # Paired per section: strip error Laplace minus equidistant, bootstrap CI over sections
    s2 = c[c["Layer annotation"].isin(LAYERS)].dropna(subset=["depth_laplace", "depth_distance", "Normalized depth from pia"])
    t = s2["Normalized depth from pia"]
    per = pd.DataFrame({"lap": (s2["depth_laplace"] - t).abs(), "dist": (s2["depth_distance"] - t).abs(),
                        "section": s2["section"]}).groupby("section").median()
    dd = (per["lap"] - per["dist"]).to_numpy()
    rngb = np.random.default_rng(0)
    boot = np.array([np.median(rngb.choice(dd, len(dd))) for _ in range(2000)])
    res["paired_strip_mae_laplace_minus_distance"] = {
        "n_sections": int(len(dd)), "median": float(np.median(dd)),
        "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
        "share_sections_laplace_better": float((dd < 0).mean())}

    # Independent order check: subclasses NOT used to find the borders
    # (inhibitory and non-oligodendrocyte glia), cortex cells only.
    indep = ["Lamp5", "Lamp5 Lhx6", "Sncg", "Vip", "Pax6", "Chandelier", "Pvalb", "Sst", "Sst Chodl",
             "Astrocyte", "Microglia-PVM", "OPC", "Endothelial", "VLMC"]
    sc = s2[s2["Subclass"].isin(indep)]
    ours = sc.groupby("Subclass")["depth_laplace"].median()
    theirs = sc.groupby("Subclass")["Normalized depth from pia"].median()
    ok = ours.index.intersection(theirs.index)
    res["independent_order"] = {"subclasses": int(len(ok)),
                                "spearman_ours_vs_seaad_medians": float(spearmanr(ours[ok], theirs[ok])[0]),
                                "medians_ours": {k: round(float(v), 3) for k, v in ours[ok].items()},
                                "medians_seaad": {k: round(float(v), 3) for k, v in theirs[ok].items()}}
    pairs = [("Vip", "Pvalb"), ("Lamp5", "Pvalb"), ("Sncg", "Pvalb"), ("Vip", "Sst"), ("Sncg", "Sst"),
             ("Astrocyte", "Oligodendrocyte")]
    cxx = cx[cx["depth_laplace"] < 1]
    secmed = cxx.groupby(["section", "Subclass"])["depth_laplace"].median().unstack()
    res["independent_pairs_share_sections_correct"] = {
        f"{a_} above {b_}": float((secmed[a_] < secmed[b_]).mean()) for a_, b_ in pairs
        if a_ in secmed and b_ in secmed}

    # Curvature (Bok): excitatory subclass depth IQR by |curvature| tertile
    if "curvature_per_mm" in cx:
        ex = cx[cx["Subclass"].isin(EXC) & cx["curvature_per_mm"].notna()].copy()
        ex["k"] = pd.qcut(ex["curvature_per_mm"].abs(), 3, labels=["low", "mid", "high"])
        q = lambda v: float(np.subtract(*np.nanquantile(v, [0.75, 0.25])))
        res["curvature_tertiles_abs_per_mm"] = [float(x) for x in ex["curvature_per_mm"].abs().quantile([1/3, 2/3])]
        res["exc_iqr_by_curvature"] = {m: {k: float(np.median([q(g[m]) for _, g in d.groupby(["section", "Subclass"]) if g[m].notna().sum() >= 20]))
                                           for k, d in ex.groupby("k", observed=True)}
                                       for m in ("depth_laplace", "depth_distance")}
    (out / "compare_methods.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
