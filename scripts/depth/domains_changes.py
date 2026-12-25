"""Which reviewed sections a new run changes, against the reviewed run.

Prints counts only. Writes a review CSV for plot_before_after.py with the
sections still open plus the good sections that change most, so a person can
judge them.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from plot_depth_validation import EXC, INH  # noqa: E402
from quality import quality_flags  # noqa: E402
from sensitivity_summary import COLS, LAYERS  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--before", type=Path, required=True)
    ap.add_argument("--after", type=Path, required=True)
    ap.add_argument("--review", type=Path, required=True)
    ap.add_argument("--review-run", type=Path, required=True, help="run that defines the numbers 01..66")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rv = pd.read_csv(a.review, dtype={"section": str})
    rc = pd.read_csv(a.review_run / "cells.csv.gz", usecols=["section", "Subclass", "depth_norm"])
    order = sorted(rc.loc[rc["Subclass"].isin(EXC + INH) & rc["depth_norm"].notna(), "section"].unique())
    num = {s: f"{k:02d}" for k, s in enumerate(order, start=1)}
    b = quality_flags(pd.read_csv(a.before / "cells.csv.gz", usecols=COLS, index_col="merfish_cell"))
    f = pd.read_csv(a.after / "cells.csv.gz", usecols=COLS, index_col="merfish_cell")
    b["after"], b["wm_after"] = f["depth_laplace"].reindex(b.index), f["in_wm"].astype(bool).reindex(b.index)
    b = b[b["q_ok"]]
    b["nr"] = b["section"].map(num)
    b = b.dropna(subset=["nr"])
    n = b[b["Subclass"].isin(EXC + INH)]
    moved = ((n["after"] - n["depth_laplace"]).abs() > 0.2) | (n["after"].isna() & n["depth_laplace"].notna())
    s = b[b["Layer annotation"].isin(LAYERS)].dropna(subset=["Normalized depth from pia", "depth_laplace", "after"])
    e = pd.DataFrame({k: (s[k] - s["Normalized depth from pia"]).abs().groupby(s["nr"]).median() for k in ("depth_laplace", "after")})
    t = pd.DataFrame({"moved": moved.groupby(n["nr"]).mean(), "derr": e["after"] - e["depth_laplace"]})
    good = t.loc[t.index.isin(rv.loc[rv["status"] == "good", "section"])]
    print({"good_sections": len(good), "over_10pct_neurons_moved": int((good["moved"] > .1).sum()),
           "over_25pct_neurons_moved": int((good["moved"] > .25).sum()),
           "strip_error_up_over_0.03": int((good["derr"] > .03).sum()), "strip_error_down_over_0.03": int((good["derr"] < -.03).sum())})
    top = good["moved"].nlargest(a.top).index
    pick = pd.concat([rv[rv["status"] != "good"], rv[rv["section"].isin(top)].assign(note="was good; changes most")])
    pick = pick[pick["section"].isin(num.values())].assign(status="issue")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    pick.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
