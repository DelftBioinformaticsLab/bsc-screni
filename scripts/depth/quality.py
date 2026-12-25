"""Quality rule for MERFISH cells, fixed on 2026-12-25 before any depth
result was looked at with it. Three levels:

  cell     30 <= transcripts ('Number of spots') <= 4,000 (SEA-AD's range).
           'Cell volume' is missing for ~80% of cells, so it is not used.
  section  the section's median transcripts per cell is at least half the
           median over all sections (drops sections with weak data).
  label    'Supertype confidence' at or above the pooled 5th percentile
           (drops the least certain labels only).

quality_flags() adds q_cell, q_section, q_label and q_ok (all three).
"""

from __future__ import annotations

import pandas as pd

SPOTS_MIN, SPOTS_MAX = 30, 4000
SECTION_FRAC = 0.5
LABEL_QUANTILE = 0.05


def quality_flags(cells: pd.DataFrame, section_col: str = "section") -> pd.DataFrame:
    out = cells.copy()
    spots = out["Number of spots"].astype(float)
    out["q_cell"] = spots.between(SPOTS_MIN, SPOTS_MAX)
    sec_med = spots.groupby(out[section_col]).median()
    ok_secs = sec_med.index[sec_med >= SECTION_FRAC * sec_med.median()]
    out["q_section"] = out[section_col].isin(ok_secs)
    conf = out["Supertype confidence"].astype(float)
    out["q_label"] = conf >= conf.quantile(LABEL_QUANTILE)
    out["q_ok"] = out["q_cell"] & out["q_section"] & out["q_label"]
    return out


def summary(q: pd.DataFrame, section_col: str = "section") -> dict:
    """Pooled counts only."""
    secs = q.groupby(section_col)["q_section"].first()
    return {"cells": int(len(q)), "pass_cell": float(q["q_cell"].mean()),
            "pass_label": float(q["q_label"].mean()), "pass_all": float(q["q_ok"].mean()),
            "sections": int(len(secs)), "sections_dropped": int((~secs).sum())}
