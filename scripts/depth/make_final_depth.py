"""Final depth table: a depth run with the sections dropped after review set
to NaN (depth and thickness columns), so nothing downstream uses them.

Sections are named in the review by their number (01..66, the sorted neuron
sections of --numbering-run); those with status 'issue' are dropped.
Decided 2026-12-25: v7, sections 02, 59, 60 dropped.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

NEURON = " IT| ET| NP| CT|L6b|Lamp5|Sncg|Vip|Pax6|Chandelier|Pvalb|Sst"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, default=Path("output/depth/run_v7"))
    ap.add_argument("--review", type=Path, default=Path("output/depth/section_review_v7.csv"))
    ap.add_argument("--numbering-run", type=Path, default=Path("output/depth/run_v6"))
    ap.add_argument("--out", type=Path, default=Path("output/depth/run_v7_final"))
    a = ap.parse_args()
    c = pd.read_csv(a.run / "cells.csv.gz")
    rv = pd.read_csv(a.review, dtype={"section": str})
    nc = pd.read_csv(a.numbering_run / "cells.csv.gz", usecols=["section", "Subclass", "depth_norm"])
    order = sorted(nc.loc[nc["Subclass"].str.contains(NEURON, regex=True) & nc["depth_norm"].notna(), "section"].unique())
    num = {f"{k:02d}": s for k, s in enumerate(order, start=1)}
    drop = {num[x] for x in rv.loc[rv["status"] == "issue", "section"] if x in num}
    cols = [x for x in c.columns if x.startswith(("depth", "thickness"))]
    c.loc[c["section"].isin(drop), cols] = float("nan")
    a.out.mkdir(parents=True, exist_ok=True)
    c.to_csv(a.out / "cells.csv.gz", index=False)
    print("sections dropped:", len(drop), "cells set to NaN:", int(c["section"].isin(drop).sum()))


if __name__ == "__main__":
    main()
