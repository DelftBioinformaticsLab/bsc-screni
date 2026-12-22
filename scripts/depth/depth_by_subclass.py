"""Cortical depth per subclass: mapped snRNA nuclei against MERFISH cells.

Each subclass sits at its own depth (L2/3 IT high, L6 IT low, oligodendrocytes
in the white matter). If the mapping keeps that laminar position, the depth the
nuclei take over should match the depth of the MERFISH cells of the same
subclass. Per subclass, ordered by MERFISH median depth:
  grey  = MERFISH cells of that subclass (their own computed depth)
  colour = mapped nuclei (depth of the argmax cell; expected depth if given)
Layer bands (L1..L6, WM) behind the plot come from the SEA-AD layer
annotation of the strip cells.

Writes <out>/depth_by_subclass.png and <out>/depth_by_subclass.csv. Both are
pooled over all donors: no donor-level rows.

Usage:
    python -I scripts/depth/depth_by_subclass.py --maps <cell2map maps folder> \
        --depth output/depth/run_v2 --out output/depth/run_v2/by_subclass [--expected <dir>]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

LAYERS = ["L1", "L2/3", "L4", "L5", "L6"]


def layer_bands(cells: pd.DataFrame, col: str) -> list[tuple[str, float, float]]:
    """(layer, top, bottom) in normalised depth from the annotated strip cells."""
    lay = cells[cells["Layer annotation"].isin(LAYERS) & cells[col].between(0, 1)]
    med = lay.groupby("Layer annotation")[col].median().reindex(LAYERS)
    q_lo = lay.groupby("Layer annotation")[col].quantile(0.1).reindex(LAYERS)
    q_hi = lay.groupby("Layer annotation")[col].quantile(0.9).reindex(LAYERS)
    edges = [0.0]
    for a, b in zip(LAYERS[:-1], LAYERS[1:]):
        edges.append(float(np.clip((q_hi[a] + q_lo[b]) / 2, edges[-1], 1)))
    edges.append(1.0)
    return [(l, edges[i], edges[i + 1]) for i, l in enumerate(LAYERS) if np.isfinite(med[l])]


def summarise(v: pd.Series) -> dict:
    v = v.dropna()
    return {"n": int(len(v)), "median": float(v.median()) if len(v) else np.nan,
            "q25": float(v.quantile(0.25)) if len(v) else np.nan,
            "q75": float(v.quantile(0.75)) if len(v) else np.nan}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--maps", type=Path, required=True)
    ap.add_argument("--depth", type=Path, required=True)
    ap.add_argument("--expected", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--col", default="depth_laplace")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    cells = pd.read_csv(a.depth / "cells.csv.gz", index_col=0, low_memory=False,
                        usecols=["merfish_cell", a.col, "Subclass", "Layer annotation"])
    cells.index = cells.index.astype(str)
    files = sorted(f for f in a.maps.glob("*.csv") if not f.stem.endswith(("_runs", "_topk")))
    nuc = pd.concat([pd.read_csv(f, low_memory=False, usecols=["nucleus_id", "Subclass",
                                                                  "matched_merfish_cell"])
                     for f in files], ignore_index=True)
    nuc["depth"] = cells[a.col].reindex(nuc["matched_merfish_cell"].astype(str)).to_numpy()
    label = "mapped nuclei (argmax cell)"
    if a.expected:
        ex = pd.read_csv(a.expected / "nuclei_expected_depth.csv.gz",
                         usecols=["nucleus_id", f"{a.col}_expected"])
        nuc = nuc.merge(ex, on="nucleus_id", how="left")
        nuc["depth"] = nuc[f"{a.col}_expected"]
        label = "mapped nuclei (expected depth)"

    subs = sorted(set(nuc["Subclass"]) & set(cells["Subclass"]),
                  key=lambda s: cells.loc[cells["Subclass"] == s, a.col].median())
    rows = []
    for s in subs:
        m, n = summarise(cells.loc[cells["Subclass"] == s, a.col]), summarise(nuc.loc[nuc["Subclass"] == s, "depth"])
        rows.append({"subclass": s, "merfish_n": m["n"], "merfish_median": m["median"],
                     "merfish_q25": m["q25"], "merfish_q75": m["q75"], "nuclei_n": n["n"],
                     "nuclei_median": n["median"], "nuclei_q25": n["q25"], "nuclei_q75": n["q75"],
                     "median_shift": n["median"] - m["median"]})
    tab = pd.DataFrame(rows)
    tab.to_csv(a.out / "depth_by_subclass.csv", index=False, float_format="%.3f")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 0.42 * len(subs) + 1.8))
    for i, (l, top, bot) in enumerate(layer_bands(cells, a.col)):
        ax.axvspan(top, bot, color="#f2f2f2" if i % 2 else "#e4e4e4", zorder=0)
        ax.text((top + bot) / 2, -0.9, l, ha="center", va="bottom", fontsize=9, color="#555")
    ax.axvspan(1.0, 1.15, color="#d9e6f2", zorder=0)
    ax.text(1.075, -0.9, "WM", ha="center", va="bottom", fontsize=9, color="#555")
    for y, s in enumerate(subs):
        mv = cells.loc[cells["Subclass"] == s, a.col].dropna().clip(0, 1.15).to_numpy()
        nv = nuc.loc[nuc["Subclass"] == s, "depth"].dropna().clip(0, 1.15).to_numpy()
        for vals, off, col in ((mv, -0.18, "#888888"), (nv, 0.18, "#d62728")):
            if len(vals) > 1:
                p = ax.violinplot(vals, positions=[y + off], vert=False, widths=0.38,
                                  showextrema=False, showmedians=True)
                for b in p["bodies"]:
                    b.set_facecolor(col), b.set_edgecolor(col), b.set_alpha(0.55)
                p["cmedians"].set_color(col)
    ax.set_yticks(range(len(subs)), subs, fontsize=9)
    ax.set_ylim(len(subs) - 0.5, -1)
    ax.set_xlim(0, 1.15)
    ax.set_xlabel("normalised cortical depth (0 = pia, 1 = white-matter border)")
    ax.plot([], [], color="#888888", lw=6, alpha=0.55, label="MERFISH cells")
    ax.plot([], [], color="#d62728", lw=6, alpha=0.55, label=label)
    ax.legend(loc="lower left", fontsize=8, frameon=True)
    ax.set_title(f"Depth per subclass, pooled over {len(files)} donors")
    fig.tight_layout()
    fig.savefig(a.out / "depth_by_subclass.png", dpi=120)
    print(tab.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
