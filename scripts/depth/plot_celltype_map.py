"""Diagnostic: cell-type map of reviewed sections, by Duco's review number.

Colours excitatory neurons, oligodendrocytes, VLMC (meninges), endothelial
cells, astrocytes and the rest, plus the computed depth next to it, so the
cause of a misplaced border can be read off. No section or donor ids.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sys
sys.path.insert(0, str(Path(__file__).parent))
import cortical_depth as cd  # noqa: E402

GROUPS = [("excitatory", lambda s: s.str.contains(" IT| ET| NP| CT|L6b", regex=True), "#e41a1c"),
          ("oligodendrocyte", lambda s: s == "Oligodendrocyte", "#377eb8"),
          ("VLMC", lambda s: s == "VLMC", "#ff7f00"),
          ("endothelial", lambda s: s == "Endothelial", "#984ea3"),
          ("astrocyte", lambda s: s == "Astrocyte", "#4daf4a")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--numbering-run", type=Path, default=Path("output/depth/run_v6"))
    ap.add_argument("--sections", nargs="+", required=True, help="review numbers, e.g. 59 60")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--set", nargs="*", default=[], help="parameters of the run, to redraw its borders")
    a = ap.parse_args()
    nc = pd.read_csv(a.numbering_run / "cells.csv.gz", usecols=["section", "Subclass", "depth_norm"])
    neur = nc["Subclass"].str.contains(" IT| ET| NP| CT|L6b|Lamp5|Sncg|Vip|Pax6|Chandelier|Pvalb|Sst", regex=True)
    order = sorted(nc.loc[neur & nc["depth_norm"].notna(), "section"].unique())
    num = {f"{k:02d}": s for k, s in enumerate(order, start=1)}
    c = pd.read_csv(a.run / "cells.csv.gz", usecols=["section", "x", "y", "Subclass", "depth_norm", "in_wm"])
    exc = ["L2/3 IT", "L4 IT", "L5 IT", "L5 ET", "L5/6 NP", "L6 IT", "L6 IT Car3", "L6 CT", "L6b"]
    c["Class"] = np.where(c["Subclass"].isin(exc), cd.EXCIT, "other")
    params = dict(cd.DEFAULTS)
    for kv in a.set:
        k, v = kv.split("=", 1); params[k] = float(v)
    a.out.mkdir(parents=True, exist_ok=True)
    for n in a.sections:
        d = c[c["section"] == num[n]]
        fig, ax = plt.subplots(1, 3, figsize=(24, 8))
        rest = pd.Series(True, index=d.index)
        for name, f, col in GROUPS:
            m = f(d["Subclass"])
            rest &= ~m
            ax[0].scatter(d.loc[m, "y"], d.loc[m, "x"], s=1.5 if name != "VLMC" else 6, c=col, label=f"{name} ({int(m.sum()):,})", rasterized=True)
        ax[0].scatter(d.loc[rest, "y"], d.loc[rest, "x"], s=0.5, c="0.8", label="other", rasterized=True, zorder=0)
        ax[0].legend(markerscale=5, fontsize=9)
        ax[0].set_title(f"Section {n}: cell types")
        sc = ax[1].scatter(d["y"], d["x"], c=d["depth_norm"], s=1, cmap="viridis", vmin=0, vmax=1, rasterized=True)
        fig.colorbar(sc, ax=ax[1], fraction=0.04)
        ax[1].set_title("computed depth")
        w = d["in_wm"].astype(bool)
        ax[2].scatter(d.loc[~w, "y"], d.loc[~w, "x"], s=0.5, c="0.75", rasterized=True)
        ax[2].scatter(d.loc[w, "y"], d.loc[w, "x"], s=1.5, c="#377eb8", rasterized=True)
        g = cd.boundaries(d, 25.0, params)
        for mask, col, lab in ((g["pia"], "#d62728", "pia"), (g["wm_b"], "#1f77b4", "WM border")):
            ij = np.argwhere(mask)
            xy = g["lo"] + (ij + 0.5) * 25.0
            ax[2].scatter(xy[:, 1], xy[:, 0], s=3, c=col, label=lab)
        ax[2].legend(markerscale=4, fontsize=9)
        ax[2].set_title("white matter cells (blue dots), pia (red), WM border (dark blue)")
        for x in ax:
            x.invert_yaxis(); x.set_aspect("equal"); x.set_xticks([]); x.set_yticks([])
        fig.tight_layout()
        fig.savefig(a.out / f"section_{n}_celltypes.png", dpi=90)
        plt.close(fig)


if __name__ == "__main__":
    main()
