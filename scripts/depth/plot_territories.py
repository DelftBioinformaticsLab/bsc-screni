"""Layer edges per section, with mapped nuclei and MERFISH cells on top.

Per section, two panels on the tissue map: the pia (black), the white-matter
border (blue) and the layer edges (dashed). The layer edges are contour lines
of the smoothed depth field at the edges of depth_by_subclass.layer_bands
(midpoints between the median depths of the SEA-AD-annotated layers).
Left: the mapped excitatory nuclei; right: the MERFISH excitatory cells of the
section as reference. Both coloured by subclass: if the mapping keeps laminar
position, the left panel looks like a thinned-out copy of the right one.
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


def depth_field(c: pd.DataFrame, g: dict, sigma_um: float = 75.0) -> np.ndarray:
    """Depth per tissue pixel: nearest MERFISH cell's depth, then a masked
    Gaussian smooth so the layer edges are lines, not cell-to-cell speckle.
    NaN outside tissue; 1 in the detected white matter."""
    px, lo, shape = g["px"], g["lo"], g["shape"]
    ii, jj = np.nonzero(g["tissue"])
    pts = np.c_[lo[0] + (ii + 0.5) * px, lo[1] + (jj + 0.5) * px]
    ok = c["depth_laplace"].notna().to_numpy()
    _, k = cKDTree(c.loc[ok, ["x", "y"]].to_numpy()).query(pts)
    raw = np.zeros(shape)
    raw[ii, jj] = c["depth_laplace"].to_numpy()[ok][k]
    w = g["tissue"].astype(float)
    sm = ndimage.gaussian_filter(raw * w, sigma_um / px) / np.maximum(ndimage.gaussian_filter(w, sigma_um / px), 1e-9)
    sm[g["wm"]] = 1.0
    sm[~g["tissue"]] = np.nan
    return sm


def plot(sec: str, c: pd.DataFrame, g: dict, nuc: pd.DataFrame, labels: list[str],
         edges: list[float], path: Path, min_nuclei: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.colors  # noqa: F401
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    d = depth_field(c, g)
    px, lo, shape = g["px"], g["lo"], g["shape"]
    ext = [lo[1], lo[1] + shape[1] * px, lo[0] + shape[0] * px, lo[0]]
    yy = lo[1] + (np.arange(shape[1]) + 0.5) * px
    xx = lo[0] + (np.arange(shape[0]) + 0.5) * px
    base = np.where(g["wm"], 2, np.where(g["tissue"], 1, 0)).astype(float)
    base[base == 0] = np.nan
    inner = edges[1:-1]  # L1|L2/3, L2/3|L4, L4|L5, L5|L6
    mids = [(edges[i] + edges[i + 1]) / 2 for i in range(len(labels))]

    exc_n = nuc[nuc["Subclass"].isin(EXC)]
    exc_c = c[c["Subclass"].isin(EXC)]
    fig, ax = plt.subplots(1, 2, figsize=(18, 8))
    for a, pts, title in ((ax[0], exc_n, f"{len(exc_n)} mapped excitatory nuclei"),
                          (ax[1], exc_c, f"{len(exc_c)} MERFISH excitatory cells (reference)")):
        a.imshow(base, extent=ext, cmap=matplotlib.colors.ListedColormap(["#f4f4f4", "#dce8f5"]),
                 vmin=0.5, vmax=2.5, interpolation="nearest")
        a.contour(yy, xx, d, levels=inner, colors="#333333", linewidths=1.3, linestyles="--")
        a.contour(yy, xx, g["wm"].astype(float), levels=[0.5], colors="#1f4e9c", linewidths=1.8)
        pia = np.nonzero(g["pia"])
        a.scatter(lo[1] + (pia[1] + 0.5) * px, lo[0] + (pia[0] + 0.5) * px, s=3, c="black", lw=0)
        for sname in EXC:
            m = pts[pts["Subclass"] == sname]
            if len(m):
                a.scatter(m["y"], m["x"], s=4 if a is ax[0] else 1.5, c=EXC_COLOURS[sname], lw=0, alpha=0.8)
        a.set_aspect("equal"), a.set_xticks([]), a.set_yticks([])
        a.set_title(title)
    handles = [Line2D([], [], color="black", lw=3, label="pia"),
               Line2D([], [], color="#1f4e9c", lw=2, label="white-matter border"),
               Line2D([], [], color="#333333", lw=1.3, ls="--",
                      label="layer edges " + " | ".join(f"{e:.2f}" for e in inner))]
    handles += [Line2D([], [], marker="o", ls="", color=EXC_COLOURS[s], label=s)
                for s in EXC if s in set(exc_n["Subclass"]) | set(exc_c["Subclass"])]
    ax[0].legend(handles=handles, loc="lower left", fontsize=7, ncol=2)
    fig.suptitle(f"{sec}   (layers from pia: {', '.join(labels)})")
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
    cells = cells.join(dep[["depth_laplace"]])  # Subclass comes from the MERFISH obs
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
