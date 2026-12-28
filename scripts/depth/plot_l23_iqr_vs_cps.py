"""Per section: the interquartile range of L2/3 IT depth against the donor's CPS.

Left: one vertical bar per section from the 25th to the 75th percentile of
L2/3 IT depth, with a dot at the median, placed at the section's CPS.
Right: the width of that range (IQR) against CPS, with Spearman's rho.
Sections are labelled with their review numbers (01-69); no ids are shown.

    python -I scripts/depth/plot_l23_iqr_vs_cps.py --run output/depth/run_v8_final
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
from plot_depth_validation import EXC, INH  # noqa: E402

CPS = "Continuous Pseudo-progression Score"


def review_numbers(numbering_run: Path, col: str, secs_now) -> dict:
    """Review numbers as in plot_depth_validation: sections of the numbering run
    in sorted order, then sections new since then numbered on (67, 68, ...)."""
    old = pd.read_csv(numbering_run / "cells.csv.gz", usecols=["section", "Subclass", col])
    secs = sorted(old.loc[old["Subclass"].isin(EXC + INH) & old[col].notna(), "section"].unique())
    lab = {s: f"{k:02d}" for k, s in enumerate(secs, start=1)}
    for s in sorted(secs_now):
        if s not in lab:
            lab[s] = f"{len(lab) + 1:02d}"
    return lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=Path("output/depth/run_v8_final"))
    ap.add_argument("--numbering-run", type=Path, default=Path("output/depth/run_v6"))
    ap.add_argument("--col", default="depth_norm")
    ap.add_argument("--subclass", default="L2/3 IT")
    ap.add_argument("--min-cells", type=int, default=50)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    out = a.out or a.run / "l23_iqr_vs_cps"
    out.mkdir(parents=True, exist_ok=True)

    c = pd.read_csv(a.run / "cells.csv.gz", usecols=["section", "Subclass", a.col, CPS])
    c = c[(c["Subclass"] == a.subclass) & c[a.col].notna()]
    g = c.groupby("section")
    s = pd.DataFrame({"q25": g[a.col].quantile(0.25), "q50": g[a.col].median(),
                      "q75": g[a.col].quantile(0.75), "n": g.size(), "cps": g[CPS].first()})
    s = s[s["n"] >= a.min_cells].dropna()
    s["iqr"] = s["q75"] - s["q25"]
    lab = review_numbers(a.numbering_run, a.col, c["section"].unique())
    s["label"] = [lab[x] for x in s.index]
    rho, p = spearmanr(s["cps"], s["iqr"])
    rho_m, p_m = spearmanr(s["cps"], s["q50"])

    fig, ax = plt.subplots(1, 2, figsize=(15, 6))
    ax[0].vlines(s["cps"], s["q25"], s["q75"], color="#4b2a7b", lw=2, alpha=.7)
    ax[0].scatter(s["cps"], s["q50"], color="#b3135a", s=18, zorder=3, label="median")
    for _, r in s.iterrows():
        ax[0].annotate(r["label"], (r["cps"], r["q75"]), fontsize=6, ha="center", va="top",
                       xytext=(0, -2), textcoords="offset points", color="#5d566b")
    ax[0].invert_yaxis()
    ax[0].set(xlabel="CPS (donor)", ylabel=f"{a.subclass} depth (0 = pia, 1 = white matter)",
              title=f"{a.subclass} depth per section: 25th-75th percentile\n"
                    f"median vs CPS: Spearman {rho_m:.2f} (p = {p_m:.2g})")
    ax[0].legend(loc="lower right")
    ax[1].scatter(s["cps"], s["iqr"], color="#2457a6", s=22)
    for _, r in s.iterrows():
        ax[1].annotate(r["label"], (r["cps"], r["iqr"]), fontsize=6, xytext=(3, 2), textcoords="offset points",
                       color="#5d566b")
    ax[1].set(xlabel="CPS (donor)", ylabel="IQR of depth",
              title=f"Spread of {a.subclass} depth vs CPS\nSpearman {rho:.2f} (p = {p:.2g}), {len(s)} sections")
    fig.text(0.5, 0.005, f"Run {a.run.name}; sections with at least {a.min_cells} {a.subclass} cells. "
             "Sections from the same donor share a CPS, so they are not independent.",
             ha="center", fontsize=8, color="#5d566b")
    fig.tight_layout(rect=(0, .03, 1, 1))
    fig.savefig(out / "l23_iqr_vs_cps.png", dpi=160)
    print(f"wrote {out / 'l23_iqr_vs_cps.png'}; sections {len(s)}; IQR vs CPS rho {rho:.3f} p {p:.3g}; "
          f"median vs CPS rho {rho_m:.3f} p {p_m:.3g}")


if __name__ == "__main__":
    main()
