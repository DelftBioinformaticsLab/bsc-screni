"""Validation figures for the cortical depth of one run.

Figure 1, ``depth_error.png``: depth error on held-out MERFISH cells.
  A  Cell2Map hold-out: MERFISH cells held out, mapped back against the rest
     (validation_all *_cells.csv). Error = |depth at the mapped position -
     the cell's own depth|, for cells mapped to the right section, per mapping
     method and scope, for equidistant and Laplace depth.
  B  Against SEA-AD's annotated strip: signed error (ours - SEA-AD) per SEA-AD
     layer, equidistant vs Laplace.

Figure 2, ``depth_sections.png``: a few sections, labelled A, B, ... (no
section or donor ids). Per section: the cells on the tissue coloured by depth,
the depth histogram of all cells, and the depth of each cell per subclass
(subclasses ordered by their pooled median depth). Dashed lines: layer edges
(midpoints between SEA-AD layer medians on the same depth column).

Usage:
    python scripts/depth/plot_depth_validation.py --run output/depth/run_v4 \
        --validation <cell2map>/validation_all --n-sections 4
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

LAYERS = ["L1", "L2/3", "L4", "L5", "L6"]
METHODS = {"depth_distance": "equidistant", "depth_laplace": "Laplace"}


def layer_edges(c: pd.DataFrame, col: str) -> list[float]:
    s = c[c["Layer annotation"].isin(LAYERS)]
    med = [s.loc[s["Layer annotation"] == L, col].median() for L in LAYERS]
    return [(a + b) / 2 for a, b in zip(med[:-1], med[1:]) if np.isfinite(a) and np.isfinite(b)]


def holdout_errors(cells: pd.DataFrame, vdir: Path) -> pd.DataFrame:
    v = pd.concat([pd.read_csv(f, low_memory=False) for f in sorted(vdir.glob("*_cells.csv"))],
                  ignore_index=True)
    v["merfish_cell"] = v["merfish_cell"].astype(str)
    v = v[v["section_correct"].astype(bool)].copy()
    out = []
    for col, name in METHODS.items():
        true_d = v["merfish_cell"].map(cells[col])
        pred = pd.Series(np.nan, index=v.index)
        for sec, idx in v[true_d.notna()].groupby("true_section").groups.items():
            c = cells[(cells["section"] == sec) & cells[col].notna()]
            if c.empty:
                continue
            _, j = cKDTree(c[["x", "y"]].to_numpy()).query(v.loc[idx, ["mapped_x", "mapped_y"]].to_numpy())
            pred.loc[idx] = c[col].to_numpy()[j]
        e = (pred - true_d).abs()
        out.append(pd.DataFrame({"depth": name, "group": v["method"].astype(str) + " / " + v["scope"].astype(str),
                                 "err": e}).dropna())
    return pd.concat(out, ignore_index=True)


def fig_error(cells: pd.DataFrame, vdir: Path | None, path: Path):
    have_v = vdir is not None and vdir.exists() and any(vdir.glob("*_cells.csv"))
    fig, ax = plt.subplots(1, 2 if have_v else 1, figsize=(15 if have_v else 8, 5.5), squeeze=False)
    ax = ax[0]
    k = 0
    colours = {"equidistant": "#2b6cb0", "Laplace": "#c05621"}
    if have_v:
        h = holdout_errors(cells, vdir)
        groups = sorted(h["group"].unique())
        w = 0.38
        for i, (name, col) in enumerate(colours.items()):
            data = [h.loc[(h["depth"] == name) & (h["group"] == g), "err"].to_numpy() for g in groups]
            pos = np.arange(len(groups)) + (i - 0.5) * w
            bp = ax[0].boxplot(data, positions=pos, widths=w * 0.9, showfliers=False, patch_artist=True)
            for b in bp["boxes"]:
                b.set_facecolor(col)
                b.set_alpha(0.6)
            for p, d in zip(pos, data):
                if len(d):
                    ax[0].text(p, np.quantile(d, 0.75) + 0.01, f"{np.median(d):.3f}", ha="center", fontsize=7)
        ax[0].set_xticks(np.arange(len(groups)))
        ax[0].set_xticklabels(groups, rotation=20, ha="right", fontsize=8)
        ax[0].set_ylabel("|mapped depth − own depth|")
        ax[0].set_title("A. Hold-out MERFISH cells mapped back (right section only)")
        ax[0].legend([plt.Rectangle((0, 0), 1, 1, fc=c, alpha=0.6) for c in colours.values()], colours.keys())
        k = 1
    s = cells[cells["Layer annotation"].isin(LAYERS)]
    truth = s["Normalized depth from pia"].to_numpy(float)
    w = 0.38
    for i, (col, name) in enumerate(METHODS.items()):
        e = s[col].to_numpy(float) - truth
        data = [e[(s["Layer annotation"] == L).to_numpy() & np.isfinite(e)] for L in LAYERS]
        pos = np.arange(len(LAYERS)) + (i - 0.5) * w
        bp = ax[k].boxplot(data, positions=pos, widths=w * 0.9, showfliers=False, patch_artist=True)
        for b in bp["boxes"]:
            b.set_facecolor(colours[name])
            b.set_alpha(0.6)
    ax[k].axhline(0, color="k", lw=0.8)
    ax[k].set_xticks(np.arange(len(LAYERS)))
    ax[k].set_xticklabels(LAYERS)
    ax[k].set_xlabel("SEA-AD layer annotation")
    ax[k].set_ylabel("our depth − SEA-AD depth")
    ax[k].set_title(("B. " if have_v else "") + "Against SEA-AD's annotated strip (all sections)")
    ax[k].legend([plt.Rectangle((0, 0), 1, 1, fc=c, alpha=0.6) for c in colours.values()], colours.keys())
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_sections(cells: pd.DataFrame, col: str, n: int, seed: int, path: Path):
    ok = cells[cells[col].notna()]
    counts = ok.groupby("section").size()
    secs = sorted(counts[counts >= 2000].index)
    rng = np.random.default_rng(seed)
    pick = sorted(rng.choice(secs, size=min(n, len(secs)), replace=False))
    order = ok.groupby("Subclass")[col].median().sort_values().index.tolist()
    edges = layer_edges(ok, col)
    cmap = plt.get_cmap("tab20")
    colour = {s: cmap(i % 20) for i, s in enumerate(order)}

    fig, ax = plt.subplots(len(pick), 3, figsize=(20, 6.2 * len(pick)),
                           gridspec_kw={"width_ratios": [1.1, 0.8, 1.3]}, squeeze=False)
    for r, sec in enumerate(pick):
        c = ok[ok["section"] == sec]
        lab = chr(ord("A") + r)
        sc = ax[r, 0].scatter(c["y"], c["x"], c=c[col], s=0.6, cmap="viridis", vmin=0, vmax=1, rasterized=True)
        ax[r, 0].invert_yaxis()
        ax[r, 0].set_aspect("equal")
        ax[r, 0].set_xticks([])
        ax[r, 0].set_yticks([])
        ax[r, 0].set_title(f"Section {lab}: cells coloured by depth (n={len(c):,})")
        fig.colorbar(sc, ax=ax[r, 0], fraction=0.04, label="depth (0 pia, 1 WM)")

        ax[r, 1].hist(c[col], bins=50, range=(0, 1), orientation="horizontal", color="0.45")
        ax[r, 1].set_ylim(1, 0)
        ax[r, 1].set_ylabel("depth")
        ax[r, 1].set_xlabel("cells")
        ax[r, 1].set_title(f"Section {lab}: all cells")

        here = [s for s in order if (c["Subclass"] == s).sum() >= 5]
        for i, s in enumerate(here):
            d = c.loc[c["Subclass"] == s, col].to_numpy()
            jit = i + rng.uniform(-0.35, 0.35, len(d))
            ax[r, 2].scatter(jit, d, s=1.2, color=colour[s], alpha=0.5, rasterized=True)
            ax[r, 2].plot([i - 0.4, i + 0.4], [np.median(d)] * 2, color="k", lw=1.2)
        ax[r, 2].set_xticks(range(len(here)))
        ax[r, 2].set_xticklabels(here, rotation=60, ha="right", fontsize=7)
        ax[r, 2].set_ylim(1, 0)
        ax[r, 2].set_ylabel("depth")
        ax[r, 2].set_title(f"Section {lab}: per subclass (black = median)")
        for a in (ax[r, 1], ax[r, 2]):
            for e in edges:
                a.axhline(e, color="0.3", ls="--", lw=0.7)
    fig.suptitle(f"Cortical depth ({col}); dashed = layer edges from SEA-AD layer medians", y=1.0)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--validation", type=Path)
    ap.add_argument("--col", default="depth_norm")
    ap.add_argument("--n-sections", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    out = a.out or a.run / "validation_plots"
    out.mkdir(parents=True, exist_ok=True)
    cols = ["merfish_cell", "section", "x", "y", "Subclass", "Layer annotation",
            "Normalized depth from pia", "depth_distance", "depth_laplace", a.col]
    cells = pd.read_csv(a.run / "cells.csv.gz", usecols=list(dict.fromkeys(cols)), index_col="merfish_cell")
    cells.index = cells.index.astype(str)
    fig_error(cells, a.validation, out / "depth_error.png")
    fig_sections(cells, a.col, a.n_sections, a.seed, out / "depth_sections.png")
    print("wrote", out)


if __name__ == "__main__":
    main()
