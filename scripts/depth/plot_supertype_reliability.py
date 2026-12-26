"""Which supertypes get a reliable depth? Nuclei only, pooled over donors.

Reliability of a nucleus = spread (SD) of the depths of its top-50 Cell2Map
candidates: small spread, the candidates agree on its depth. Per supertype
(at least --min-n nuclei with a depth): median spread. The 20 most and 20
least reliable supertypes are shown as heatmaps of supertype x depth bin,
colour = share of that supertype's nuclei in the bin (the count is in the
row label). A third panel shows all nuclei: spread x depth, colour = count.
Writes the figure and a pooled per-supertype CSV (no donor information).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maps", type=Path, required=True, help="maps_topk/cell2map with <donor>.csv")
    ap.add_argument("--expected", type=Path, required=True, help="expected_depth folder")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-n", type=int, default=200)
    ap.add_argument("--top", type=int, default=20)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    meta = pd.concat([pd.read_csv(f, usecols=["nucleus_id", "Supertype", "Subclass"])
                      for f in sorted(a.maps.glob("*.csv")) if not f.name.endswith("_runs.csv")])
    e = pd.read_csv(a.expected / "nuclei_expected_depth.csv.gz",
                    usecols=["nucleus_id", "depth_norm_expected", "depth_norm_sd"])
    d = meta.merge(e, on="nucleus_id").dropna(subset=["depth_norm_expected", "depth_norm_sd"])
    g = d.groupby("Supertype")
    tab = pd.DataFrame({"n": g.size(), "median_spread": g["depth_norm_sd"].median(),
                        "median_depth": g["depth_norm_expected"].median(),
                        "subclass": g["Subclass"].agg(lambda s: s.mode().iat[0])})
    tab = tab[tab["n"] >= a.min_n].sort_values("median_spread")
    tab.round(4).to_csv(a.out / "supertype_reliability.csv")
    best, worst = tab.head(a.top), tab.tail(a.top)
    bins = np.linspace(0, 1, 21)

    def mat(rows):
        m = np.vstack([np.histogram(d.loc[d["Supertype"] == s, "depth_norm_expected"], bins)[0] for s in rows.index]).astype(float)
        return m / m.sum(axis=1, keepdims=True)

    fig = plt.figure(figsize=(20, 11))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.05], wspace=0.55)
    vmax = max(mat(best).max(), mat(worst).max())
    for k, (rows, title) in enumerate(((best, f"{a.top} most reliable supertypes"), (worst, f"{a.top} least reliable supertypes"))):
        ax = fig.add_subplot(gs[0, k])
        im = ax.imshow(mat(rows), aspect="auto", cmap="magma", vmin=0, vmax=vmax, extent=(0, 1, len(rows), 0))
        ax.set_yticks(np.arange(len(rows)) + 0.5)
        ax.set_yticklabels([f"{s} (n={int(r.n):,}, spread {r.median_spread:.3f})" for s, r in rows.iterrows()], fontsize=8)
        ax.set_xlabel("depth (0 pia, 1 white matter)")
        ax.set_title(title + "\nsorted by median spread of top-50 depths", fontsize=11)
        fig.colorbar(im, ax=ax, fraction=0.04, label="share of the supertype's nuclei")
    ax = fig.add_subplot(gs[0, 2])
    h = ax.hist2d(d["depth_norm_expected"], d["depth_norm_sd"], bins=[40, 40], range=[[0, 1], [0, 0.35]], cmap="magma", cmin=1)
    ax.set_xlabel("depth (0 pia, 1 white matter)")
    ax.set_ylabel("spread of top-50 depths (lower = more reliable)")
    ax.set_title(f"All {len(d):,} nuclei: reliability x depth", fontsize=11)
    fig.colorbar(h[3], ax=ax, fraction=0.04, label="nuclei")
    fig.suptitle("Depth reliability per supertype (final depth v8, nuclei, pooled over donors)", fontsize=13)
    fig.savefig(a.out / "supertype_reliability.png", dpi=120, bbox_inches="tight")
    print(f"supertypes shown out of {len(tab)} with n >= {a.min_n}; nuclei {len(d)}")
    print("spread range of supertype medians:", round(tab['median_spread'].min(), 3), "-", round(tab['median_spread'].max(), 3))


if __name__ == "__main__":
    main()
