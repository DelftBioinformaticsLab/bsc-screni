"""Expected cortical depth per nucleus from its top-k Cell2Map matches.

The argmax join gives each nucleus the depth of its single best MERFISH cell.
Here each nucleus gets the probability-weighted mean depth of its K most likely
cells (renormalised over the candidates that have a depth), and the weighted
standard deviation as its uncertainty. A nucleus whose candidates sit in
different layers gets a large spread, so the depth model can down-weight it.

Inputs: <maps>/<donor>_topk.npz from map_donor.py --topk, and cells.csv.gz
from scripts/depth/cortical_depth.py (index = MERFISH cell id).
Writes <out>/nuclei_expected_depth.csv.gz (one row per nucleus) and
<out>/summary.json with pooled numbers only (no donor-level rows): the job log
and summary are what gets read, the per-nucleus table stays on the cluster.

Usage:
    python scripts/cell2map/expected_depth.py --maps output/cell2map/maps_topk/cell2map \
        --depth output/depth/run --out output/cell2map/expected_depth
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def weighted(depth: np.ndarray, p: np.ndarray, min_mass: float) -> dict[str, np.ndarray]:
    """Weighted mean and SD over the candidates with a depth (NaN = none)."""
    has = np.isfinite(depth) & (p > 0)
    w = np.where(has, p, 0.0)
    mass = w.sum(axis=1)
    ok = mass >= min_mass
    wn = w / np.where(mass > 0, mass, 1.0)[:, None]
    d0 = np.where(has, depth, 0.0)
    mean = (wn * d0).sum(axis=1)
    sd = np.sqrt(np.clip((wn * (d0 - mean[:, None]) ** 2).sum(axis=1), 0, None))
    mean[~ok], sd[~ok] = np.nan, np.nan
    return {"mean": mean, "sd": sd, "mass": mass}


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--maps", type=Path, required=True, help="Folder with <donor>_topk.npz")
    a.add_argument("--depth", type=Path, required=True, help="Folder with cells.csv.gz")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--cols", nargs="+", default=["depth_norm", "depth_laplace", "depth_distance"])
    a.add_argument("--min-mass", type=float, default=0.5,
                   help="Need at least this share of the top-k mass on cells with a depth")
    args = a.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    cells = pd.read_csv(args.depth / "cells.csv.gz", index_col=0, low_memory=False)
    cells.index = cells.index.astype(str)
    cols = [c for c in args.cols if c in cells.columns]
    lookup = {c: cells[c].astype(float) for c in cols}

    parts = []
    files = sorted(args.maps.glob("*_topk.npz"))
    for f in files:
        z = np.load(f, allow_pickle=False)
        ids, cand, p = z["nucleus_id"].astype(str), z["cell"].astype(str), z["p"].astype(float)
        df = pd.DataFrame({"nucleus_id": ids, "topk_mass": p.sum(axis=1)})
        flat = pd.Index(cand.ravel())
        for c in cols:
            dep = lookup[c].reindex(flat).to_numpy().reshape(cand.shape)
            w = weighted(dep, p, args.min_mass)
            df[f"{c}_argmax"] = dep[:, 0]
            df[f"{c}_expected"] = w["mean"]
            df[f"{c}_sd"] = w["sd"]
            df[f"{c}_mass"] = w["mass"]
        parts.append(df)
    nuc = pd.concat(parts, ignore_index=True)
    nuc.to_csv(args.out / "nuclei_expected_depth.csv.gz", index=False)

    summ = {"donor_files": len(files), "nuclei": int(len(nuc)), "k": int(cand.shape[1]),
            "topk_mass_median": float(nuc["topk_mass"].median())}
    for c in cols:
        e, m, s = nuc[f"{c}_expected"], nuc[f"{c}_argmax"], nuc[f"{c}_sd"]
        both = e.notna() & m.notna()
        summ[c] = {
            "coverage_argmax": float(m.notna().mean()),
            "coverage_expected": float(e.notna().mean()),
            "spearman_argmax_vs_expected": float(e[both].rank().corr(m[both].rank())),
            "mean_abs_diff_argmax_vs_expected": float((e[both] - m[both]).abs().mean()),
            "sd_quantiles": {q: float(s.quantile(q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
            "share_sd_over_0.1": float((s > 0.1).mean()),
        }
    (args.out / "summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
