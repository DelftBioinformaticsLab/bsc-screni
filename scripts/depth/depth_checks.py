"""Checks for the computed cortical depth, and the hand-over to the nuclei.

Reads the output of cortical_depth.py and the Cell2Map maps, and writes
<out>/summary.json plus small CSV tables:

  coverage   nuclei with a depth before (SEA-AD strip only) and after (computed)
  check 1    computed vs SEA-AD depth on the annotated strip, per section
  check 2    layer order of excitatory subclasses, per donor (MERFISH and nuclei)
  check 3    hold-out depth error with computed depth for every held-out cell
             (needs the validation_all *_cells.csv files)
  check 4    thickness and per-donor agreement against AD progression (CPS)

Usage:
    python scripts/depth/depth_checks.py --depth output/depth/run \
        --maps <cell2map_all_donors.csv> --validation <validation_all dir> --out output/depth/checks
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ORDER = ["L2/3 IT", "L4 IT", "L5 IT", "L6 IT", "L6b"]
METHODS = ["depth_laplace", "depth_laplace_phi", "depth_distance", "depth_laplace_cal", "depth_distance_cal"]
UM = ["depth_um", "depth_laplace_um", "depth_um_cal", "depth_laplace_um_cal"]


def order_ok(med: pd.Series) -> bool | float:
    m = med.reindex(ORDER).dropna()
    if len(m) < 4:
        return np.nan
    return bool(np.all(np.diff(m.to_numpy()) > 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=Path, required=True)
    ap.add_argument("--maps", type=Path, required=True)
    ap.add_argument("--validation", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    S = {}

    cells = pd.read_csv(a.depth / "cells.csv.gz", index_col=0, low_memory=False)
    cells.index = cells.index.astype(str)
    secs = pd.read_csv(a.depth / "sections.csv")

    # check 1: agreement with the SEA-AD strip, per section, scored on the
    # half of the strip not used for calibration
    for m in METHODS + UM:
        if f"{m}_mae" not in secs:
            continue
        sp = secs[f"{m}_spearman"]
        S[f"check1_{m}"] = dict(
            sections_scored=int(sp.notna().sum()), sections_total=len(secs),
            sections_spearman_ge_0_9=int((sp >= 0.9).sum()),
            median_spearman=float(sp.median()), median_mae=float(secs[f"{m}_mae"].median()),
            median_bias=float(secs[f"{m}_bias"].median()) if f"{m}_bias" in secs else None)
    if "seaad_thickness_um" in secs:
        S["thickness_um_median"] = dict(seaad=float(secs["seaad_thickness_um"].median()),
                                        ours=float(secs["our_thickness_um"].median()),
                                        spearman_across_sections=float(spearmanr(secs["seaad_thickness_um"], secs["our_thickness_um"], nan_policy="omit")[0]))
    S["sections_without_pia_or_wm"] = secs.loc[secs["frac_cells_with_laplace"] < 0.5, "section"].tolist()
    S["merfish_cells_with_laplace"] = float(np.isfinite(cells["depth_laplace"]).mean())

    # pooled agreement on all annotated cortex cells
    ann = cells["Layer annotation"].isin(["L1", "L2/3", "L4", "L5", "L6"]) & cells["Normalized depth from pia"].notna()
    for m in [m for m in METHODS if m in cells]:
        ok = ann & cells[m].notna()
        S[f"pooled_{m}"] = dict(n=int(ok.sum()),
                                spearman=float(spearmanr(cells.loc[ok, m], cells.loc[ok, "Normalized depth from pia"])[0]),
                                median_abs_err=float((cells.loc[ok, m] - cells.loc[ok, "Normalized depth from pia"]).abs().median()))
    # per SEA-AD layer: median computed depth (compare with SEA-AD's layer medians)
    lay = cells[ann].groupby("Layer annotation")[["Normalized depth from pia"] + [m for m in METHODS if m in cells]].median().round(3)
    lay.to_csv(a.out / "layer_medians.csv")
    S["layer_medians"] = {c: {str(k): float(x) for k, x in lay[c].items()} for c in lay.columns}

    # nuclei: hand-over through matched_merfish_cell
    maps = pd.read_csv(a.maps, low_memory=False)
    maps["matched_merfish_cell"] = maps["matched_merfish_cell"].astype(str)
    keep = [c for c in METHODS + UM + ["thickness_um", "thickness_laplace_um", "in_wm"] if c in cells]
    nuc = maps.join(cells[keep], on="matched_merfish_cell")
    S["coverage"] = dict(nuclei=len(nuc),
                         before_seaad=float(nuc["mapped_normalized_depth_from_pia"].notna().mean()),
                         after_laplace=float(nuc["depth_laplace"].notna().mean()),
                         after_distance=float(nuc["depth_distance"].notna().mean()),
                         after_laplace_cal=float(nuc["depth_laplace_cal"].notna().mean()) if "depth_laplace_cal" in nuc else None,
                         matched_cell_found=float(nuc["matched_merfish_cell"].isin(cells.index).mean()))
    both = nuc["mapped_normalized_depth_from_pia"].notna() & nuc["depth_laplace"].notna()
    S["nuclei_on_strip_agreement"] = dict(
        n=int(both.sum()),
        spearman=float(spearmanr(nuc.loc[both, "depth_laplace"], nuc.loc[both, "mapped_normalized_depth_from_pia"])[0]))
    nuc[["nucleus_id", "Donor ID", "Subclass", "matched_merfish_cell", "mapped_section"] + keep +
        ["Continuous Pseudo-progression Score"]].to_csv(
        a.out / "nuclei_depth.csv.gz", index=False)

    # check 2: layer order of excitatory subclasses per donor
    res2 = {}
    for name, df, sub in (("merfish", cells, "Subclass"), ("nuclei", nuc, "Subclass")):
        per = df.groupby(["Donor ID", sub])["depth_laplace"].median().unstack()
        ok = per.apply(order_ok, axis=1)
        res2[name] = dict(donors=int(ok.notna().sum()), correct_order=int((ok == True).sum()),  # noqa: E712
                          wrong=sorted(ok[ok == False].index.astype(str).tolist()))  # noqa: E712
        per.reindex(columns=[c for c in ORDER if c in per.columns]).round(3).to_csv(a.out / f"check2_{name}_subclass_medians.csv")
    S["check2"] = res2

    # check 3: hold-out error with computed depth for every held-out cell.
    # The validation files keep the true cell and the mapped (x, y); when the
    # right section was picked, the mapped depth is that of the nearest MERFISH
    # cell to (x, y) in that section.
    if a.validation and a.validation.exists():
        from scipy.spatial import cKDTree
        v = pd.concat([pd.read_csv(f, low_memory=False) for f in sorted(a.validation.glob("*_cells.csv"))],
                      ignore_index=True)
        v["merfish_cell"] = v["merfish_cell"].astype(str)
        ok = v["section_correct"].astype(bool)
        cols = [m for m in ("depth_laplace", "depth_laplace_cal", "depth_laplace_um_cal") if m in cells]
        res3 = []
        for m in cols:
            v["true_d"] = v["merfish_cell"].map(cells[m])
            v["pred_d"] = np.nan
            okm = ok & v["true_d"].notna()
            for sec, idx in v[okm].groupby("true_section").groups.items():
                c = cells[cells["section"] == sec]
                if c.empty:
                    continue
                _, j = cKDTree(c[["x", "y"]].to_numpy()).query(v.loc[idx, ["mapped_x", "mapped_y"]].to_numpy())
                v.loc[idx, "pred_d"] = c[m].to_numpy()[j]
            e = (v["pred_d"] - v["true_d"]).abs()
            g = e.groupby([v["scope"], v["method"]])
            res3.append(pd.DataFrame({"depth": m, "n": g.count(), "median_abs_err": g.median().round(4)}))
        t3 = pd.concat(res3)
        t3.to_csv(a.out / "check3_holdout.csv")
        S["check3"] = {f"{r.depth}/{k[0]}/{k[1]}": dict(n=int(r.n), median_abs_err=float(r.median_abs_err)) for k, r in t3.iterrows()}
        S["check3_section_correct"] = {f"{k[0]}/{k[1]}": float(x) for k, x in v.groupby(["scope", "method"])["section_correct"].mean().round(3).items()}

    # check 4: AD progression
    don = cells[~cells["in_wm"].astype(bool)].groupby("Donor ID").agg(
        thickness_um=("thickness_laplace_um", "median"), cps=("Continuous Pseudo-progression Score", "first"))
    agree = cells[ann].assign(err=lambda x: (x["depth_laplace"] - x["Normalized depth from pia"]).abs()) \
        .groupby("Donor ID")["err"].median()
    don["strip_abs_err"] = agree
    don.round(4).to_csv(a.out / "check4_donors.csv")
    ok = don.dropna()
    S["check4"] = dict(donors=len(ok),
                       thickness_vs_cps_spearman=float(spearmanr(ok["thickness_um"], ok["cps"])[0]),
                       thickness_vs_cps_p=float(spearmanr(ok["thickness_um"], ok["cps"])[1]),
                       error_vs_cps_spearman=float(spearmanr(ok["strip_abs_err"], ok["cps"])[0]),
                       error_vs_cps_p=float(spearmanr(ok["strip_abs_err"], ok["cps"])[1]))

    (a.out / "summary.json").write_text(json.dumps(S, indent=2, default=str))
    print(json.dumps(S, indent=2, default=str))


if __name__ == "__main__":
    main()
