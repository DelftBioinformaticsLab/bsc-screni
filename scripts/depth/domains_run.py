"""Fit the tissue domains, sweep their settings, or write a full depth run.

  explore  pooled mean mix per domain (no section or donor output)
  sweep    every --variant, strip error pooled over tune and test donors
  run      one variant to <out>/cells.csv.gz + sections.csv, the format of
           cortical_depth.py

Domains are always fitted on the tune donors of sensitivity_summary.py
(half of the donors, seed 0), never on SEA-AD's strip.
"""

from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
import cortical_depth as cd  # noqa: E402
import domains_boundaries as db  # noqa: E402
from quality import quality_flags  # noqa: E402

G: dict = {}
LAYERS = cd.CORTEX_LAYERS


def tune_donors(donors, seed=0):
    donors = sorted(donors)
    return set(np.random.default_rng(seed).choice(donors, size=len(donors) // 2, replace=False))


def _sample(args):
    s, d, px, n = args
    _, tissue, F, wide, rel = db.features(G["by"][s], G["subs"], px, cd.DEFAULTS, d)
    ii = np.flatnonzero(tissue.ravel())
    ii = np.random.default_rng(0).choice(ii, size=min(n, len(ii)), replace=False)
    f = lambda a: a.reshape(-1, a.shape[-1])[ii]  # noqa: E731
    return f(F), f(wide), rel.ravel()[ii]


def make_model(pool, d, px, n=2000, restarts=8):
    secs = [s for s in G["by"] if G["donor"][s] in G["tune"]]
    parts = pool.map(_sample, [(s, d, px, n) for s in secs])
    X, wide, rel = (np.concatenate([q[i] for q in parts]) for i in range(3))
    c = db.fit(X, int(d["k"]), restarts=restarts)
    lab = np.concatenate([((x[:, None] - c[None]) ** 2).sum(-1).argmin(1) for x in np.array_split(X, 20)])
    mix = np.stack([wide[lab == k].mean(0) for k in range(len(c))])
    r = np.array([rel[lab == k].mean() for k in range(len(c))])
    names = db.name_domains(mix, r, G["subs"], G["excit"], d["low_rel"])
    return dict(d=d, subclasses=G["subs"], centres=c, names=names), mix, r, np.bincount(lab, minlength=len(c)) / len(lab)


def _depth(args):
    s, model, px = args
    c = G["by"][s]
    if model is not None:
        cd.boundaries = lambda cells, px_, p: db.boundaries(cells, px_, p, model)
    else:
        cd.boundaries = G["rules"]
    dep, info, _, _ = cd.section_depth(c, px, cd.DEFAULTS)
    return s, dep, info


def score(c):
    """Pooled numbers for one run."""
    q = c[c["q_ok"]]
    out = {"sections": int(q.loc[q["depth_laplace"].notna(), "section"].nunique()),
           "coverage": float(q["depth_laplace"].notna().mean()), "wm": float(q["in_wm"].astype(bool).mean())}
    s = q[q["Layer annotation"].isin(LAYERS) & q["Normalized depth from pia"].notna()]
    out["strip_covered"] = float(s["depth_laplace"].notna().mean())
    s = s.dropna(subset=["depth_laplace"])
    for n, m in (("tune", s["Donor ID"].isin(G["tune"])), ("test", ~s["Donor ID"].isin(G["tune"]))):
        e = s.loc[m, "depth_laplace"] - s.loc[m, "Normalized depth from pia"]
        out[f"{n}_big"] = float((e.abs() > 0.25).mean())
        out[f"{n}_mae"], out[f"{n}_bias"] = float(e.abs().median()), float(e.median())
        out[f"{n}_rho"] = float(spearmanr(s.loc[m, "depth_laplace"], s.loc[m, "Normalized depth from pia"])[0])
    if G["flagged"]:
        e = (s["depth_laplace"] - s["Normalized depth from pia"]).abs()
        f = s["section"].isin(G["flagged"])
        out["flagged_mae"], out["good_mae"] = float(e[f].median()), float(e[~f].median())
    # outside the strip: how tight each layer-bound type sits within a section
    o = q[q["Layer annotation"].isin(LAYERS).to_numpy() == False]  # noqa: E712
    o = o[~o["in_wm"].astype(bool)].dropna(subset=["depth_laplace"])
    sp = []
    for t in ("L2/3 IT", "L4 IT", "L5 IT", "L6 IT", "L6 CT"):
        g = o[o["Subclass"] == t].groupby("section")["depth_laplace"]
        iqr = (g.quantile(0.75) - g.quantile(0.25))[g.size() >= 50]
        sp.append(iqr.median())
    out["spread_outside"] = float(np.mean(sp))
    return out


def flagged_sections(review, run):
    """Section names behind Duco's review numbers with status "issue"."""
    neur = ["L2/3 IT", "L4 IT", "L5 IT", "L5 ET", "L5/6 NP", "L6 IT", "L6 IT Car3", "L6 CT", "L6b", "Lamp5",
            "Lamp5 Lhx6", "Sncg", "Vip", "Pax6", "Chandelier", "Pvalb", "Sst", "Sst Chodl"]
    rv = pd.read_csv(review, dtype={"section": str})
    rc = pd.read_csv(run / "cells.csv.gz", usecols=["section", "Subclass", "depth_norm"])
    order = sorted(rc.loc[rc["Subclass"].isin(neur) & rc["depth_norm"].notna(), "section"].unique())
    num = {f"{k:02d}": x for k, x in enumerate(order, start=1)}
    return {num[x] for x in rv.loc[rv["status"] == "issue", "section"] if x in num}


def run(pool, model, px):
    r = pool.map(_depth, [(s, model, px) for s in G["by"]], chunksize=1)
    dep = pd.concat([x.assign(section=s) for s, x, _ in r])
    return dep, r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["explore", "sweep", "run"])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--px", type=float, default=25.0)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--variant", action="append", default=[], help='"key=value key=value"; repeat for a sweep')
    ap.add_argument("--review", type=Path, help="section review CSV; reported only, never used to choose")
    ap.add_argument("--review-run", type=Path)
    a = ap.parse_args()
    G["flagged"] = flagged_sections(a.review, a.review_run) if a.review else set()
    cells = cd.load_cells()
    cells = quality_flags(cells, "Section")
    G["by"] = {s: c for s, c in cells.groupby("Section", sort=True)}
    G["donor"] = {s: c["Donor ID"].iloc[0] for s, c in G["by"].items()}
    G["tune"] = tune_donors(set(G["donor"].values()))
    G["subs"] = sorted(cells["Subclass"].unique())
    G["excit"] = set(cells.loc[cells["Class"] == cd.EXCIT, "Subclass"].unique())
    G["rules"] = cd.boundaries
    variants = a.variant or [""]
    rows = []
    with Pool(a.jobs) as pool:
        if a.mode == "sweep":
            dep, _ = run(pool, None, a.px)
            rows.append({"variant": "rules_v7", **score(cells.join(dep))})
        for v in variants:
            d = dict(db.DOM)
            for kv in v.split():
                k, x = kv.split("=")
                if k not in d:
                    raise SystemExit(f"unknown setting {k}")
                d[k] = float(x)
            model, mix, rel, share = make_model(pool, d, a.px)
            nm = np.array(["WM", "L1", "cortex"])[model["names"]]
            if a.mode == "explore":
                t = pd.DataFrame(mix, columns=G["subs"]).assign(name=nm, rel_exc=rel, share=share)
                print(f"== {v or 'default'}")
                for _, x in t.sort_values("rel_exc").iterrows():
                    top = x[G["subs"]].astype(float).sort_values(ascending=False).head(6)
                    print(f"{x['name']:7s} share {x['share']:.2f} rel_exc {x['rel_exc']:.2f} "
                          f"exc {x[sorted(G['excit'])].sum():.2f} | " + ", ".join(f"{i} {y:.2f}" for i, y in top.items()))
                continue
            dep, r = run(pool, model, a.px)
            c = cells.join(dep)
            rows.append({"variant": v or "default", "n_wm_l1_ctx": "/".join(str(int((model["names"] == i).sum())) for i in range(3)), **score(c)})
            print(json.dumps(rows[-1]), flush=True)
            if a.mode == "run":
                write(a, c, r, d)
    if rows:
        print(pd.DataFrame(rows).round(4).to_string())
        if a.out and a.mode == "sweep":
            a.out.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).round(4).to_csv(a.out / "sweep.csv", index=False)


def write(a, c, r, d):
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "params.json").write_text(json.dumps(dict(method="domains", px=a.px, **cd.DEFAULTS, domains=d), indent=2))
    rows = []
    for s, dep, info in r:
        info.update(cd.agreement(G["by"][s], dep.copy()))
        rows.append(dict(info, section=s, donor=G["donor"][s], n_cells=len(dep)))
    c = cd.add_depth_norm(c, "laplace")
    pd.DataFrame(rows).to_csv(a.out / "sections.csv", index=False)
    c = c.drop(columns=["Section", "Class", "Genes detected"] + [x for x in c if x.startswith("q_")])
    c.index.name = "merfish_cell"
    c.to_csv(a.out / "cells.csv.gz")


if __name__ == "__main__":
    main()
