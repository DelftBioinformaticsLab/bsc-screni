"""Null depths for the circularity control (decided 2026-12-25).

Each nucleus got its depth through an expression match with a MERFISH cell
of its own subclass. The null keeps the subclass and the donor but breaks
the link with expression: every nucleus gets the depth of K random MERFISH
cells of the same donor and subclass (cells with a depth, cortex only).
Rerunning the depth analysis on each null column gives the range of "depth
effects" the matching alone can produce; a real effect must clearly exceed it.

Inputs: <maps>/<donor>_topk.npz (map_donor.py --topk; the top candidate
gives the nucleus's MERFISH subclass) and <depth>/cells.csv.gz.
Writes <out>/null_depths.npz (nucleus_id, null: n x K float32) and
<out>/null_summary.json (pooled: per-subclass correlation of the null with
the mapped depth, which should be near 0).

Usage:
    python scripts/depth/null_depths.py --maps <maps_topk dir> --depth output/depth/run_v6 --out output/depth/null --k 100
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maps", type=Path, required=True)
    ap.add_argument("--depth", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--col", default="depth_norm")
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cells = pd.read_csv(a.depth / "cells.csv.gz", usecols=["merfish_cell", "Donor ID", "Subclass", a.col, "in_wm"],
                        index_col="merfish_cell")
    cells.index = cells.index.astype(str)
    pool = cells[cells[a.col].notna() & ~cells["in_wm"].astype(bool)]
    groups = {k: g[a.col].to_numpy(np.float32) for k, g in pool.groupby(["Donor ID", "Subclass"])}
    rng = np.random.default_rng(a.seed)
    ids, nulls, real, subs = [], [], [], []
    for f in sorted(a.maps.glob("*_topk.npz")):
        z = np.load(f, allow_pickle=True)
        nid, top = z["nucleus_id"].astype(str), z["cell"][:, 0].astype(str)
        meta = cells.reindex(top)
        for i in range(len(nid)):
            key = (meta["Donor ID"].iat[i], meta["Subclass"].iat[i])
            d = groups.get(key)
            if d is None or len(d) < 5:
                continue
            ids.append(nid[i]); subs.append(key[1]); real.append(meta[a.col].iat[i])
            nulls.append(rng.choice(d, a.k))
    null = np.vstack(nulls).astype(np.float32)
    np.savez_compressed(a.out / "null_depths.npz", nucleus_id=np.array(ids), null=null)
    df = pd.DataFrame({"sub": subs, "real": real, "null0": null[:, 0]})
    corr = df.dropna().groupby("sub").apply(lambda g: float(np.corrcoef(g["real"], g["null0"])[0, 1]) if len(g) > 50 else np.nan)
    summ = {"nuclei": len(ids), "k": a.k, "null_vs_real_corr_median_over_subclasses": float(np.nanmedian(corr)),
            "null_vs_real_corr_max_abs": float(np.nanmax(np.abs(corr)))}
    (a.out / "null_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
