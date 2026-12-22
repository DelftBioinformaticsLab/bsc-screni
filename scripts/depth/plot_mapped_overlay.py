"""Mapped snRNA nuclei on top of each MERFISH section with its drawn borders.

Per section, three panels on the same coordinates:
1. MERFISH cells (grey), the detected pia (black) and white-matter border (blue),
   and the nuclei Cell2Map placed in this section (coloured by class).
2. The same nuclei coloured by the cortical depth they take over (argmax cell).
3. The same nuclei coloured by mapping confidence: the spread of the expected
   depth when expected_depth.py has run, otherwise p_top1.
Several nuclei can land on one MERFISH cell; marker size grows with that count.

The borders are recomputed with cortical_depth.boundaries and the same
DEFAULTS as the depth run, so they match the depth values exactly.
Output: one PNG per section in <out> (stays on the cluster storage).

Usage:
    python -I scripts/depth/plot_mapped_overlay.py --maps <cell2map maps folder> \
        --depth output/depth/run_v2 --out output/depth/run_v2/overlay \
        [--expected <expected_depth folder>] [--sections S1 S2]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cortical_depth as cd  # noqa: E402

CLASS_COLOURS = {"Neuronal: Glutamatergic": "#d62728", "Neuronal: GABAergic": "#1f77b4",
                 "Non-neuronal and Non-neural": "#2ca02c"}


def border_xy(mask: np.ndarray, g: dict) -> np.ndarray:
    i, j = np.nonzero(mask)
    return np.c_[g["lo"][0] + (i + 0.5) * g["px"], g["lo"][1] + (j + 0.5) * g["px"]]


def plot(sec: str, c: pd.DataFrame, g: dict, nuc: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pia, wm = border_xy(g["pia"], g), border_xy(g["wm_b"] & ~g["pia"], g)
    counts = nuc.groupby("matched_merfish_cell").size()
    nuc = nuc.drop_duplicates("matched_merfish_cell").copy()
    nuc["n"] = nuc["matched_merfish_cell"].map(counts).to_numpy()
    size = 4 + 6 * np.sqrt(nuc["n"].to_numpy() - 1)

    fig, ax = plt.subplots(1, 3, figsize=(21, 7))
    for a in ax:
        a.scatter(c["y"], c["x"], s=0.3, c="#cccccc", lw=0, rasterized=True)
        a.scatter(pia[:, 1], pia[:, 0], s=3, c="black", lw=0, label="pia")
        a.scatter(wm[:, 1], wm[:, 0], s=3, c="blue", lw=0, label="white-matter border")
        a.set_aspect("equal")
        a.invert_yaxis()
        a.set_xticks([]), a.set_yticks([])
    cls = c["Class"].reindex(nuc["matched_merfish_cell"].to_numpy()).reset_index(drop=True)
    cls.index = nuc.index
    for k, col in CLASS_COLOURS.items():
        m = (cls == k).to_numpy()
        ax[0].scatter(nuc["y"][m], nuc["x"][m], s=size[m], c=col, lw=0, alpha=0.7, label=k)
    ax[0].legend(loc="lower left", fontsize=8, markerscale=3)
    ax[0].set_title(f"{len(counts)} MERFISH cells receive {int(counts.sum())} nuclei")

    sc1 = ax[1].scatter(nuc["y"], nuc["x"], s=size, c=nuc["depth_laplace"], cmap="viridis",
                        vmin=0, vmax=1, lw=0)
    fig.colorbar(sc1, ax=ax[1], shrink=0.6, label="depth taken over (0 pia, 1 WM)")
    ax[1].set_title("depth per nucleus (argmax cell)")

    if "depth_laplace_sd" in nuc and nuc["depth_laplace_sd"].notna().any():
        v, lab, vmax, cmap = nuc["depth_laplace_sd"], "spread of expected depth (SD)", 0.2, "magma_r"
    else:
        v, lab, vmax, cmap = nuc["p_top1"], "p_top1 (share on chosen cell)", None, "magma"
    sc2 = ax[2].scatter(nuc["y"], nuc["x"], s=size, c=v, cmap=cmap, vmin=0, vmax=vmax, lw=0)
    fig.colorbar(sc2, ax=ax[2], shrink=0.6, label=lab)
    ax[2].set_title("mapping confidence")
    fig.suptitle(sec)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--maps", type=Path, required=True, help="Folder with <donor>.csv from map_donor.py")
    ap.add_argument("--depth", type=Path, required=True, help="Depth run folder (cells.csv.gz)")
    ap.add_argument("--expected", type=Path, help="expected_depth.py output folder (optional)")
    ap.add_argument("--merfish", type=Path, default=cd.MERFISH)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sections", nargs="*")
    ap.add_argument("--px", type=float, default=25.0)
    a = ap.parse_args()

    files = sorted(f for f in a.maps.glob("*.csv") if not f.stem.endswith(("_runs", "_topk")))
    maps = pd.concat([pd.read_csv(f, low_memory=False) for f in files], ignore_index=True)
    maps["matched_merfish_cell"] = maps["matched_merfish_cell"].astype(str)
    dep = pd.read_csv(a.depth / "cells.csv.gz", index_col=0, low_memory=False,
                      usecols=["merfish_cell", "depth_laplace"])
    dep.index = dep.index.astype(str)
    maps = maps.join(dep, on="matched_merfish_cell")
    if a.expected:
        ex = pd.read_csv(a.expected / "nuclei_expected_depth.csv.gz",
                         usecols=["nucleus_id", "depth_laplace_sd"])
        maps = maps.merge(ex, on="nucleus_id", how="left")

    cells = cd.load_cells(a.merfish)
    secs = a.sections or sorted(set(maps["mapped_section"].astype(str)))
    done = 0
    for s in secs:
        c = cells[cells["Section"].astype(str) == s].copy()
        c.index = c.index.astype(str)
        nuc = maps[maps["mapped_section"].astype(str) == s]
        if c.empty or nuc.empty:
            continue
        g = cd.boundaries(c, a.px, cd.DEFAULTS)
        plot(s, c, g, nuc, a.out / f"{s}.png")
        done += 1
    print(f"{done} section plots from {len(files)} mapped donors in {a.out}")


if __name__ == "__main__":
    main()
