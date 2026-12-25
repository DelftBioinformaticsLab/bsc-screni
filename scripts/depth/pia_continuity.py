"""How continuous is the pia? Per section: share of the candidate edge called
pia, and the number of separate pia pieces (8-connected), for one or more
depth runs (each recomputed with its params.json). Pooled medians only."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
import cortical_depth as cd  # noqa: E402

EXC = ["L2/3 IT", "L4 IT", "L5 IT", "L5 ET", "L5/6 NP", "L6 IT", "L6 IT Car3", "L6 CT", "L6b"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    a = ap.parse_args()
    cells = pd.read_csv(a.runs[0] / "cells.csv.gz", usecols=["section", "x", "y", "Subclass"])
    cells["Class"] = np.where(cells["Subclass"].isin(EXC), cd.EXCIT, "other")
    res = {}
    for r in a.runs:
        prm = json.loads((r / "params.json").read_text()); px = prm.pop("px")
        pieces, share = [], []
        for s, c in cells.groupby("section"):
            g = cd.boundaries(c, px, prm)
            n = ndimage.label(g["pia"], structure=np.ones((3, 3)))[1]
            cand = cd.edge(g["tissue"]) & g["cortex"]
            pieces.append(n); share.append(g["pia"].sum() / max(cand.sum(), 1))
        res[r.name] = {"median_pia_pieces": float(np.median(pieces)), "p90_pia_pieces": float(np.quantile(pieces, .9)),
                       "median_share_of_edge_called_pia": float(np.median(share))}
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
