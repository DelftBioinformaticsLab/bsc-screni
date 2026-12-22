"""Layer and subclass territories per section, with the mapped nuclei on top.

Per section, two panels on the tissue map:
1. Layer territories: every tissue pixel takes the layer of its nearest MERFISH
   cell, from that cell's computed depth and the layer edges of
   depth_by_subclass.layer_bands (SEA-AD layer annotation of the strip cells);
   white matter from the detected WM mask. The mapped excitatory nuclei are
   drawn on top, coloured by subclass.
2. Subclass territories: for each excitatory subclass with enough nuclei in
   the section, the smallest region holding half of its nuclei (smoothed
   density), outlined in the subclass colour over the layer territories.
If the mapping keeps laminar position, L2/3 IT sits in L2/3, L4 IT in L4, etc.
Output: one PNG per section in <out> (stays on the cluster storage).

Usage:
    python -I scripts/depth/plot_territories.py --maps <cell2map maps folder> \
        --depth output/depth/run_v2 --out output/depth/run_v2/territories [--sections S1 S2]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cortical_depth as cd  # noqa: E402
from depth_by_subclass import layer_bands  # noqa: E402

EXC = ["L2/3 IT", "L4 IT", "L5 IT", "L5 ET", "L5/6 NP", "L6 IT", "L6 IT Car3", "L6 CT", "L6b"]
EXC_COLOURS = dict(zip(EXC, ["#e41a1c", "#ff7f00", "#4daf4a", "#984ea3", "#a65628",
                             "#377eb8", "#17becf", "#f781bf", "#000000"]))
LAYER_COLOURS = ["#fafafa", "#ececec", "#d9d9d9", "#c4c4c4", "#a8a8a8", "#c6dbef"]  # L1..L6, WM


def territory(c: pd.DataFrame, g: dict, edges: list[float]) -> np.ndarray:
    """Layer index per pixel (0..4 = L1..L6 bands, 5 = WM, -1 = outside tissue)."""
    px, lo, shape = g["px"], g["lo"], g["shape"]
    ii, jj = np.nonzero(g["tissue"])
    pts = np.c_[lo[0] + (ii + 0.5) * px, lo[1] + (jj + 0.5) * px]
    ok = c["depth_laplace"].notna().to_numpy()
    tree = cKDTree(c.loc[ok, ["x", "y"]].to_numpy())
    _, k = tree.query(pts)
    d = c["depth_laplace"].to_numpy()[ok][k]
    lay = np.digitize(d, edges[1:-1])  # 0..len(edges)-2
    out = np.full(shape, -1, dtype=int)
    out[ii, jj] = lay
    out[g["wm"]] = len(edges) - 1
    return out


def half_mass_region(xy: np.ndarray, g: dict, sigma_um: float = 150.0) -> np.ndarray:
    px, lo, shape = g["px"], g["lo"], g["shape"]
    ij = np.floor((xy - lo) / px).astype(int)
    ij = ij[(ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < shape[0]) & (ij[:, 1] < shape[1])]
    h = np.zeros(shape)
    np.add.at(h, (ij[:, 0], ij[:, 1]), 1.0)
    h = ndimage.gaussian_filter(h, sigma_um / px) * g["tissue"]
    v = np.sort(h.ravel())[::-1]
    cut = v[np.searchsorted(np.cumsum(v), 0.5 * v.sum())]
    return h >= cut


def plot(sec: str, c: pd.DataFrame, g: dict, nuc: pd.DataFrame, labels: list[str],
         edges: list[float], path: Path, min_nuclei: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    terr = territory(c, g, edges)
    px, lo, shape = g["px"], g["lo"], g["shape"]
    ext = [lo[1], lo[1] + shape[1] * px, lo[0] + shape[0] * px, lo[0]]
    img = np.ma.masked_less(terr, 0)
    cmap = ListedColormap(LAYER_COLOURS[:len(labels) + 1])

    fig, ax = plt.subplots(1, 2, figsize=(18, 8))
    for a in ax:
        a.imshow(img, extent=ext, cmap=cmap, vmin=-0.5, vmax=len(labels) + 0.5, interpolation="nearest")
        a.set_aspect("equal"), a.set_xticks([]), a.set_yticks([])
    exc = nuc[nuc["Subclass"].isin(EXC)]
    for s in EXC:
        m = exc[exc["Subclass"] == s]
        if len(m):
            ax[0].scatter(m["y"], m["x"], s=5, c=EXC_COLOURS[s], lw=0, alpha=0.8)
    ax[0].set_title(f"layer territories + {len(exc)} mapped excitatory nuclei")

    yy = lo[1] + (np.arange(shape[1]) + 0.5) * px
    xx = lo[0] + (np.arange(shape[0]) + 0.5) * px
    shown = []
    for s in EXC:
        m = exc[exc["Subclass"] == s]
        if len(m) < min_nuclei:
            continue
        reg = half_mass_region(m[["x", "y"]].to_numpy(), g)
        ax[1].contour(yy, xx, reg.astype(float), levels=[0.5], colors=[EXC_COLOURS[s]], linewidths=2)
        shown.append(s)
    ax[1].set_title("subclass territories (region holding half of its nuclei)")

    layer_handles = [Patch(color=LAYER_COLOURS[i], label=l) for i, l in enumerate(labels + ["WM"])]
    sub_handles = [Patch(color=EXC_COLOURS[s], label=s) for s in EXC if s in set(exc["Subclass"])]
    ax[0].legend(handles=layer_handles + sub_handles, loc="lower left", fontsize=7, ncol=2)
    ax[1].legend(handles=[Patch(color=EXC_COLOURS[s], label=s) for s in shown], loc="lower left", fontsize=7)
    fig.suptitle(sec)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--maps", type=Path, required=True)
    ap.add_argument("--depth", type=Path, required=True)
    ap.add_argument("--merfish", type=Path, default=cd.MERFISH)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sections", nargs="*")
    ap.add_argument("--px", type=float, default=25.0)
    ap.add_argument("--min-nuclei", type=int, default=15, help="for a subclass territory")
    a = ap.parse_args()

    dep = pd.read_csv(a.depth / "cells.csv.gz", index_col=0, low_memory=False,
                      usecols=["merfish_cell", "depth_laplace", "Layer annotation", "Subclass"])
    dep.index = dep.index.astype(str)
    bands = layer_bands(dep, "depth_laplace")
    labels = [b[0] for b in bands]
    edges = [bands[0][1]] + [b[2] for b in bands]

    files = sorted(f for f in a.maps.glob("*.csv") if not f.stem.endswith(("_runs", "_topk")))
    maps = pd.concat([pd.read_csv(f, low_memory=False, usecols=["Subclass", "x", "y", "mapped_section"])
                      for f in files], ignore_index=True)
    cells = cd.load_cells(a.merfish)
    cells.index = cells.index.astype(str)
    cells = cells.join(dep[["depth_laplace"]])
    secs = a.sections or sorted(set(maps["mapped_section"].astype(str)))
    done, no_depth = 0, 0
    for s in secs:
        c = cells[cells["Section"].astype(str) == s]
        nuc = maps[maps["mapped_section"].astype(str) == s]
        if c.empty or nuc.empty:
            continue
        if c["depth_laplace"].notna().sum() < 10:  # no pia or WM found: no depth, no territories
            no_depth += 1
            continue
        g = cd.boundaries(c, a.px, cd.DEFAULTS)
        plot(s, c, g, nuc, labels, edges, a.out / f"{s}.png", a.min_nuclei)
        done += 1
    print(f"{done} section plots ({no_depth} sections skipped: no depth) from {len(files)} mapped donors in {a.out}; layer edges {np.round(edges, 3).tolist()}")


if __name__ == "__main__":
    main()
