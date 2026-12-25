"""Argmax depth or expected depth for the nuclei? Tested on the MERFISH hold-out.

Held-out MERFISH cells were mapped back onto the rest of their donor (Cell2Map,
subclass-matched, donor scope, same seed as the main hold-out) and their 50
most likely reference cells kept (validation_holdout.py --topk 50). Each
held-out cell's true depth is its own depth in the depth run; candidates
get theirs from the same run. Compared per held-out cell:

  argmax      depth of the single most likely reference cell
  top-k mean  probability-weighted mean depth over the k most likely
              (k = 5, 10, 20, 50; probabilities renormalised over candidates
              that have a depth)
  random      depth of a random reference cell of the same subclass and donor

Cells in sections without a depth, or in the sections dropped after review,
are left out. Pooled numbers only: <out>/argmax_vs_expected.json and a figure.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

KS = (5, 10, 20, 50)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topk-dir", type=Path, required=True)
    ap.add_argument("--depth", type=Path, default=Path("output/depth/run_v7"))
    ap.add_argument("--drop-review", type=Path, help="review CSV; sections marked 'issue' are left out")
    ap.add_argument("--numbering-run", type=Path, default=Path("output/depth/run_v6"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    c = pd.read_csv(a.depth / "cells.csv.gz", usecols=["merfish_cell", "section", "Donor ID", "Subclass", "depth_norm"],
                    index_col="merfish_cell")
    c.index = c.index.astype(str)
    drop = set()
    if a.drop_review:
        rv = pd.read_csv(a.drop_review, dtype={"section": str})
        nc = pd.read_csv(a.numbering_run / "cells.csv.gz", usecols=["section", "Subclass", "depth_norm"])
        neur = nc["Subclass"].str.contains(" IT| ET| NP| CT|L6b|Lamp5|Sncg|Vip|Pax6|Chandelier|Pvalb|Sst", regex=True)
        order = sorted(nc.loc[neur & nc["depth_norm"].notna(), "section"].unique())
        num = {f"{k:02d}": s for k, s in enumerate(order, start=1)}
        drop = {num[x] for x in rv.loc[rv["status"] == "issue", "section"] if x in num}
    dep = c["depth_norm"].where(~c["section"].isin(drop))
    pools = {k: g.index.to_numpy() for k, g in c[dep.notna()].groupby(["Donor ID", "Subclass"])}
    rng = np.random.default_rng(a.seed)
    rows = []
    for f in sorted(a.topk_dir.glob("*_topk.npz")):
        z = np.load(f, allow_pickle=True)
        ids, cand, p = z["merfish_cell"].astype(str), z["cell"].astype(str), z["p"].astype(float)
        true = dep.reindex(ids).to_numpy()
        cd = dep.reindex(cand.ravel()).to_numpy().reshape(cand.shape)
        r = {"true": true, "argmax": cd[:, 0], "p_top1": p[:, 0]}
        for k in KS:
            d, w = cd[:, :k], np.where(np.isfinite(cd[:, :k]), p[:, :k], 0.0)
            s = w.sum(axis=1)
            r[f"top{k}"] = np.where(s > 0, np.nansum(np.nan_to_num(d) * w, axis=1) / np.where(s > 0, s, 1), np.nan)
            if k == 50:
                m = r["top50"][:, None]
                r["sd50"] = np.where(s > 0, np.sqrt(np.sum(w * (np.nan_to_num(d) - m) ** 2, axis=1) / np.where(s > 0, s, 1)), np.nan)
        meta = c.reindex(ids)
        rnd = []
        for dn, sb, cid in zip(meta["Donor ID"], meta["Subclass"], ids):
            pool = pools.get((dn, sb))
            pool = pool[pool != cid] if pool is not None else None
            rnd.append(dep[rng.choice(pool)] if pool is not None and len(pool) else np.nan)
        r["random"] = np.array(rnd, float)
        rows.append(pd.DataFrame(r))
    t = pd.concat(rows, ignore_index=True)
    t = t[np.isfinite(t["true"]) & np.isfinite(t["argmax"])]
    cols = ["argmax"] + [f"top{k}" for k in KS] + ["random"]
    err = {m: (t[m] - t["true"]).abs() for m in cols}
    res = {"n_heldout_cells": int(len(t)), "sections_dropped": len(drop),
           "median_abs_error": {m: float(e.median()) for m, e in err.items()},
           "mean_abs_error": {m: float(e.mean()) for m, e in err.items()},
           "share_off_by_more_than_0.2": {m: float((e > 0.2).mean()) for m, e in err.items()}}
    # paired: top-50 minus argmax, bootstrap over cells
    dd = (err["top50"] - err["argmax"]).to_numpy()
    dd = dd[np.isfinite(dd)]
    b = [np.median(rng.choice(dd, len(dd))) for _ in range(1000)]
    res["paired_top50_minus_argmax"] = {"median": float(np.median(dd)), "mean": float(dd.mean()),
                                        "ci95_median": [float(np.quantile(b, .025)), float(np.quantile(b, .975))],
                                        "share_cells_top50_better": float((dd < 0).mean())}
    # does the top-50 spread flag the bad matches? error by spread quartile
    q = pd.qcut(t["sd50"], 4, labels=["lowest", "2", "3", "highest"])
    res["argmax_error_by_sd50_quartile"] = {str(k): float(v) for k, v in err["argmax"].groupby(q, observed=True).median().items()}
    res["top50_error_by_sd50_quartile"] = {str(k): float(v) for k, v in err["top50"].groupby(q, observed=True).median().items()}
    (a.out / "argmax_vs_expected.json").write_text(json.dumps(res, indent=2))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    med = [res["median_abs_error"][m] for m in cols]
    ax[0].bar(cols, med, color=["#b3001b"] + ["#5c564d"] * len(KS) + ["#bbbbbb"])
    ax[0].set_ylabel("median depth error (0-1 scale)")
    ax[0].set_title(f"Hold-out depth error, {len(t):,} MERFISH cells")
    for i, v in enumerate(med):
        ax[0].text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    ql = list(res["argmax_error_by_sd50_quartile"])
    x = np.arange(len(ql))
    ax[1].bar(x - 0.2, [res["argmax_error_by_sd50_quartile"][k] for k in ql], 0.4, label="argmax", color="#b3001b")
    ax[1].bar(x + 0.2, [res["top50_error_by_sd50_quartile"][k] for k in ql], 0.4, label="top-50 mean", color="#5c564d")
    ax[1].set_xticks(x); ax[1].set_xticklabels([f"{k} spread" for k in ql])
    ax[1].set_ylabel("median depth error"); ax[1].legend()
    ax[1].set_title("Error by spread of the top-50 depths")
    fig.tight_layout()
    fig.savefig(a.out / "argmax_vs_expected.png", dpi=110)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
