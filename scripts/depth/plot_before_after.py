"""Before / after figures for the sections Duco flagged in the review.

Per flagged section one page: left the "before" run, right the "after" run;
top row the neurons on the tissue coloured by depth, bottom row the depth per
neuronal subclass. Sections keep Duco's review numbers (01..66, the sorted
neuron sections of --review-run); no section or donor ids are shown.

Writes <out>/before_after_flagged.pdf and <out>/before_after/section_NN.png.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from plot_depth_validation import EXC, INH, layer_edges, subclass_order  # noqa: E402

COLS = ["section", "x", "y", "Subclass", "Layer annotation", "Normalized depth from pia", "depth_norm"]


def load(run: Path) -> pd.DataFrame:
    return pd.read_csv(run / "cells.csv.gz", usecols=COLS)


def panel(fig, ax_map, ax_strip, c, edges, order, colour, title, rng):
    n = c[c["Subclass"].isin(EXC + INH) & c["depth_norm"].notna()]
    sc = ax_map.scatter(n["y"], n["x"], c=n["depth_norm"], s=0.8, cmap="viridis", vmin=0, vmax=1, rasterized=True)
    ax_map.invert_yaxis(); ax_map.set_aspect("equal"); ax_map.set_xticks([]); ax_map.set_yticks([])
    ax_map.set_title(f"{title} (neurons with depth: {len(n):,})", fontsize=10)
    fig.colorbar(sc, ax=ax_map, fraction=0.04)
    here = [s for s in order if (n["Subclass"] == s).sum() >= 5]
    for i, s in enumerate(here):
        d = n.loc[n["Subclass"] == s, "depth_norm"].to_numpy()
        ax_strip.scatter(i + rng.uniform(-0.35, 0.35, len(d)), d, s=1, color=colour[s], alpha=0.5, rasterized=True)
        ax_strip.plot([i - 0.4, i + 0.4], [np.median(d)] * 2, color="k", lw=1.2)
    ax_strip.set_xticks(range(len(here))); ax_strip.set_xticklabels(here, rotation=60, ha="right", fontsize=7)
    ax_strip.set_ylim(1, 0); ax_strip.set_ylabel("depth")
    for e in edges:
        ax_strip.axhline(e, color="0.3", ls="--", lw=0.7)
    s = c[c["Layer annotation"].isin(["L1", "L2/3", "L4", "L5", "L6"])].dropna(subset=["depth_norm", "Normalized depth from pia"])
    if len(s) >= 30:
        err = (s["depth_norm"] - s["Normalized depth from pia"]).abs().median()
        ax_strip.set_title(f"per subclass; error vs SEA-AD strip {err:.3f}", fontsize=9)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--before", type=Path, required=True)
    ap.add_argument("--after", type=Path, required=True)
    ap.add_argument("--before-label", default="before")
    ap.add_argument("--after-label", default="after")
    ap.add_argument("--review", type=Path, required=True)
    ap.add_argument("--review-run", type=Path, default=Path("output/depth/run_v6"))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from matplotlib.backends.backend_pdf import PdfPages
    rv = pd.read_csv(a.review, dtype={"section": str})
    rc = pd.read_csv(a.review_run / "cells.csv.gz", usecols=["section", "Subclass", "depth_norm"])
    order_secs = sorted(rc.loc[rc["Subclass"].isin(EXC + INH) & rc["depth_norm"].notna(), "section"].unique())
    num = {f"{k:02d}": s for k, s in enumerate(order_secs, start=1)}
    flagged = rv[rv["status"] == "issue"]
    b, af = load(a.before), load(a.after)
    edges_b, edges_a = layer_edges(b.dropna(subset=["depth_norm"]), "depth_norm"), layer_edges(af.dropna(subset=["depth_norm"]), "depth_norm")
    order = subclass_order(b[b["Subclass"].isin(EXC + INH)].dropna(subset=["depth_norm"]), "depth_norm", True)
    cmap = plt.get_cmap("tab20"); colour = {s: cmap(i % 20) for i, s in enumerate(order)}
    pdir = a.out / "before_after"; pdir.mkdir(parents=True, exist_ok=True)
    with PdfPages(a.out / "before_after_flagged.pdf") as pdf:
        for _, r in flagged.iterrows():
            sec = num.get(r["section"])
            if sec is None:
                continue
            rng = np.random.default_rng(0)
            fig, ax = plt.subplots(2, 2, figsize=(18, 12), gridspec_kw={"height_ratios": [1.2, 1]})
            panel(fig, ax[0, 0], ax[1, 0], b[b["section"] == sec], edges_b, order, colour, a.before_label, rng)
            panel(fig, ax[0, 1], ax[1, 1], af[af["section"] == sec], edges_a, order, colour, a.after_label, rng)
            txt = [str(x) for x in (r["problems"], r["note"]) if isinstance(x, str) and x.strip()]
            note = (" | Duco: " + "; ".join(txt)) if txt else ""
            fig.suptitle(f"Section {r['section']}{note}", fontsize=12)
            fig.tight_layout()
            pdf.savefig(fig, dpi=100)
            fig.savefig(pdir / f"section_{r['section']}.png", dpi=90)
            plt.close(fig)
    print("pages:", len(flagged))


if __name__ == "__main__":
    main()
