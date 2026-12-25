"""Paired comparison of depth runs on SEA-AD's strip, bootstrapped over donors.

Same cells for every run (strip cells that pass the quality rule and have a
depth in all runs). Prints pooled numbers and counts only.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from domains_run import flagged_sections, tune_donors  # noqa: E402
from quality import quality_flags  # noqa: E402
from sensitivity_summary import COLS, LAYERS  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", nargs="+", required=True, help="name=dir; the first is the reference")
    ap.add_argument("--review", type=Path, required=True)
    ap.add_argument("--review-run", type=Path, required=True)
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    runs = dict(r.split("=", 1) for r in a.runs)
    base, dep = None, {}
    for n, p in runs.items():
        c = pd.read_csv(Path(p) / "cells.csv.gz", usecols=COLS, index_col="merfish_cell")
        if base is None:
            base = quality_flags(c)
        elif not (len(c) == len(base) and c.index.isin(base.index).all()):
            raise SystemExit(f"{n}: other cells than the reference")
        dep[n] = c["depth_laplace"]
    c = base[["section", "Donor ID"]].assign(truth=base["Normalized depth from pia"])
    c = c[base["q_ok"] & base["Layer annotation"].isin(LAYERS)]
    for n in runs:
        c[n] = dep[n].reindex(c.index)
    n0 = len(c)
    c = c.dropna()
    print(f"strip cells {n0:,}, with a depth in every run {len(c):,}")
    tune = tune_donors(set(base["Donor ID"]))
    fl = flagged_sections(a.review, a.review_run)
    t = c["Donor ID"].isin(tune)
    f = c["section"].isin(fl)
    names, rows = list(runs), []
    for g, m in {"all": t | ~t, "tune": t, "test": ~t, "flagged": f, "good": ~f, "good, test": ~f & ~t}.items():
        s = c[m]
        err = s[names].sub(s["truth"], axis=0).abs()
        by = [err.loc[i].to_numpy() for i in s.groupby("Donor ID").groups.values()]
        rng = np.random.default_rng(0)
        bs = np.array([np.median(np.concatenate([by[k] for k in rng.integers(0, len(by), len(by))]), axis=0)
                       for _ in range(a.boot)])
        med = np.array([np.median(x, axis=0) for x in by])
        for j, n in enumerate(names):
            d = bs[:, j] - bs[:, 0]
            rows.append({"cells": g, "run": n, "donors": len(by), "error": err[n].median(), "off_by_0.25": (err[n] > .25).mean(),
                         "diff": err[n].median() - err[names[0]].median(), "lo": np.quantile(d, .025), "hi": np.quantile(d, .975),
                         "donors_better": int((med[:, j] < med[:, 0]).sum())})
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
