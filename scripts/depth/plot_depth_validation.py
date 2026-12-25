"""Validation figures for the cortical depth of one run.

Figure 1, ``depth_error.png``: depth error on held-out MERFISH cells.
  A  Cell2Map vs a random cell of the same subclass: MERFISH cells held out
     and mapped back against all of the donor's sections (as for nuclei;
     validation_all *_cells.csv, scope donor). Error = |depth at the mapped
     position - the cell's own depth| on ``--col``, cells mapped to the right
     section; the tick labels give the share that got the right section.
  B  Against SEA-AD's annotated strip: signed error (ours - SEA-AD) per SEA-AD
     layer, equidistant vs Laplace.

Figure 2, ``depth_sections.png``: a few sections, labelled A, B, ... (no
section or donor ids). Per section: the cells on the tissue coloured by depth,
the depth histogram of all cells, and the depth of each cell per subclass
(subclasses ordered by their pooled median depth). Dashed lines: layer edges
(midpoints between SEA-AD layer medians on the same depth column).

Figure 2b, ``depth_sections_neurons.png``: the same, neuronal subclasses only
(excitatory in layer order, then inhibitory).

Figure 0, ``tissue_excitatory_layers.png``: the same sections as measured,
excitatory subclasses coloured, all other cells grey (no computed depth).

Figure 3, ``depth_heatmap_neurons.png``: neuronal subclasses x depth bins,
coloured by the share of each subclass's cells per bin, pooled and for the
same sections A, B, ... (cortex cells only).

Usage:
    python scripts/depth/plot_depth_validation.py --run output/depth/run_v4 \
        --validation <cell2map>/validation_all --n-sections 4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

LAYERS = ["L1", "L2/3", "L4", "L5", "L6"]
METHODS = {"depth_distance": "equidistant", "depth_laplace": "Laplace"}
HOLDOUT_METHODS = {"cell2map": "Cell2Map", "random": "random cell\nof same subclass"}
EXC = ["L2/3 IT", "L4 IT", "L5 IT", "L5 ET", "L5/6 NP", "L6 IT", "L6 IT Car3", "L6 CT", "L6b"]
INH = ["Lamp5", "Lamp5 Lhx6", "Sncg", "Vip", "Pax6", "Chandelier", "Pvalb", "Sst", "Sst Chodl"]


def layer_edges(c: pd.DataFrame, col: str) -> list[float]:
    s = c[c["Layer annotation"].isin(LAYERS)]
    med = [s.loc[s["Layer annotation"] == L, col].median() for L in LAYERS]
    return [(a + b) / 2 for a, b in zip(med[:-1], med[1:]) if np.isfinite(a) and np.isfinite(b)]


def holdout_errors(cells: pd.DataFrame, vdir: Path, col: str) -> tuple[pd.DataFrame, dict]:
    """Depth error of held-out cells in the real-mapping setup (scope donor:
    all of the donor's sections stacked), Cell2Map and random only, for ALL
    held-out cells, also those mapped to another section.

    The argmax lands on a real MERFISH cell and the files keep its original
    (x, y) but not its section, so the matched cell is recovered as the cell
    of the same donor at exactly that position (< 0.5 um; ambiguous or
    unmatched rows are dropped and counted). Error = |depth of the matched
    cell - the held-out cell's own depth|. Returns the errors with a
    right_section flag, plus pooled counts."""
    v = pd.concat([pd.read_csv(f, low_memory=False) for f in sorted(vdir.glob("*_cells.csv"))],
                  ignore_index=True)
    v = v[(v["scope"] == "donor") & v["method"].isin(HOLDOUT_METHODS)].copy()
    v["merfish_cell"] = v["merfish_cell"].astype(str)
    v["donor"] = v["merfish_cell"].map(cells["Donor ID"])
    v["true_d"] = v["merfish_cell"].map(cells[col])
    v["pred_d"] = np.nan
    n_amb = 0
    for donor, idx in v.groupby("donor").groups.items():
        c = cells[cells["Donor ID"] == donor]
        tree = cKDTree(c[["x", "y"]].to_numpy())
        q = v.loc[idx, ["mapped_x", "mapped_y"]].to_numpy()
        hits = tree.query_ball_point(q, r=0.5)
        dep = c[col].to_numpy()
        names = c.index.to_numpy()
        own = v.loc[idx, "merfish_cell"].to_numpy()
        pred = np.full(len(idx), np.nan)
        for i, h in enumerate(hits):
            h = [j for j in h if names[j] != own[i]]
            if len(h) == 1:
                pred[i] = dep[h[0]]
            elif len(h) > 1:
                n_amb += 1
        v.loc[idx, "pred_d"] = pred
    err = pd.DataFrame({"method": v["method"], "right_section": v["section_correct"].astype(bool),
                        "err": (v["pred_d"] - v["true_d"]).abs()})
    info = {"n_heldout": int(len(v)), "n_ambiguous": int(n_amb),
            "n_with_error": int(err["err"].notna().sum()),
            "share_right_section": v.groupby("method")["section_correct"].apply(
                lambda x: float(x.astype(bool).mean())).to_dict()}
    err = err.dropna()
    for m in HOLDOUT_METHODS:
        e = err[err["method"] == m]
        info[m] = {k: (float(g["err"].median()) if len(g) else None) for k, g in
                   [("all", e), ("right_section", e[e["right_section"]]), ("wrong_section", e[~e["right_section"]])]}
    return err, info


def fig_error(cells: pd.DataFrame, vdir: Path | None, col: str, path: Path):
    have_v = vdir is not None and vdir.exists() and any(vdir.glob("*_cells.csv"))
    fig, ax = plt.subplots(1, 2 if have_v else 1, figsize=(14 if have_v else 8, 5.5), squeeze=False,
                           gridspec_kw={"width_ratios": [0.7, 1.3]} if have_v else None)
    ax = ax[0]
    k = 0
    colours = {"equidistant": "#2b6cb0", "Laplace": "#c05621"}
    if have_v:
        h, info = holdout_errors(cells, vdir, col)
        (path.parent / "holdout_summary.json").write_text(json.dumps(info, indent=2))
        groups = [("all", None), ("right section", True), ("wrong section", False)]
        w = 0.38
        for i, (m, c) in enumerate(zip(HOLDOUT_METHODS, ["#2f855a", "0.6"])):
            data = [h.loc[(h["method"] == m) & ((h["right_section"] == f) if f is not None else True), "err"].to_numpy()
                    for _, f in groups]
            pos = np.arange(len(groups)) + (i - 0.5) * w
            bp = ax[0].boxplot(data, positions=pos, widths=w * 0.9, showfliers=False, patch_artist=True)
            for bx in bp["boxes"]:
                bx.set_facecolor(c)
                bx.set_alpha(0.7)
            for p_, d in zip(pos, data):
                if len(d):
                    ax[0].text(p_, np.quantile(d, 0.75) + 0.015, f"{np.median(d):.3f}", ha="center", fontsize=7)
        ax[0].set_xticks(range(len(groups)))
        ax[0].set_xticklabels([g for g, _ in groups], fontsize=9)
        sh = info["share_right_section"]
        ax[0].legend([plt.Rectangle((0, 0), 1, 1, fc=c, alpha=0.7) for c in ["#2f855a", "0.6"]],
                     [f"{HOLDOUT_METHODS[m].replace(chr(10), ' ')} (right section {sh.get(m, np.nan):.0%})"
                      for m in HOLDOUT_METHODS], fontsize=8, loc="upper left")
        ax[0].set_ylabel("|depth of matched cell − own depth|")
        ax[0].set_title("A. Held-out MERFISH cells mapped back\n(against all of the donor's sections, as for nuclei)",
                        fontsize=10)
        k = 1
    s = cells[cells["Layer annotation"].isin(LAYERS)]
    truth = s["Normalized depth from pia"].to_numpy(float)
    w = 0.38
    for i, (col, name) in enumerate(METHODS.items()):
        e = s[col].to_numpy(float) - truth
        data = [e[(s["Layer annotation"] == L).to_numpy() & np.isfinite(e)] for L in LAYERS]
        pos = np.arange(len(LAYERS)) + (i - 0.5) * w
        bp = ax[k].boxplot(data, positions=pos, widths=w * 0.9, showfliers=False, patch_artist=True)
        for b in bp["boxes"]:
            b.set_facecolor(colours[name])
            b.set_alpha(0.6)
    ax[k].axhline(0, color="k", lw=0.8)
    ax[k].set_xticks(np.arange(len(LAYERS)))
    ax[k].set_xticklabels(LAYERS)
    ax[k].set_xlabel("SEA-AD layer annotation")
    ax[k].set_ylabel("our depth − SEA-AD depth")
    ax[k].set_title(("B. " if have_v else "") + "Against SEA-AD's annotated strip (all sections)")
    ax[k].legend([plt.Rectangle((0, 0), 1, 1, fc=c, alpha=0.6) for c in colours.values()], colours.keys())
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def subclass_order(ok: pd.DataFrame, col: str, neurons: bool) -> list:
    if neurons:
        present = set(ok["Subclass"])
        inh = ok[ok["Subclass"].isin(INH)].groupby("Subclass")[col].median().sort_values().index.tolist()
        return [s for s in EXC if s in present] + inh
    return ok.groupby("Subclass")[col].median().sort_values().index.tolist()


def section_borders(all_cells: pd.DataFrame, params: dict, px: float) -> list:
    """Recompute the pia and the white-matter border of one section with the
    run's parameters (all cell types, as in the run). Returns [(xy, colour, label)]."""
    import cortical_depth as cdm
    c = all_cells.copy()
    c["Class"] = np.where(c["Subclass"].isin(EXC), cdm.EXCIT, "other")
    g = cdm.boundaries(c, px, params)
    out = []
    for mask, colr, lab in ((g["pia"], "#d62728", "inferred pia"), (g["wm_b"], "#111111", "white matter starts")):
        ij = np.argwhere(mask)
        out.append((g["lo"] + (ij + 0.5) * px, colr, lab))
    return out


def draw_section_row(fig, ax, c: pd.DataFrame, col: str, lab: str, what: str, order: list,
                     colour: dict, edges: list, rng, borders: list | None = None):
    """One section: tissue coloured by depth, depth histogram, per-subclass strip.
    borders: optional [(xy, colour, label)] drawn on the tissue map."""
    sc = ax[0].scatter(c["y"], c["x"], c=c[col], s=0.6, cmap="viridis", vmin=0, vmax=1, rasterized=True)
    for xy, colr, blab in borders or []:
        if len(xy):
            ax[0].scatter(xy[:, 1], xy[:, 0], s=2.5, c=colr, marker="s", linewidths=0, label=blab, rasterized=True)
    if borders:
        ax[0].legend(loc="lower left", fontsize=7, markerscale=3, frameon=True)
    ax[0].invert_yaxis()
    ax[0].set_aspect("equal")
    ax[0].set_xticks([])
    ax[0].set_yticks([])
    ax[0].set_title(f"Section {lab}: {what} coloured by depth (n={len(c):,})")
    fig.colorbar(sc, ax=ax[0], fraction=0.04, label="depth (0 pia, 1 WM)")
    ax[1].hist(c[col], bins=50, range=(0, 1), orientation="horizontal", color="0.45")
    ax[1].set_ylim(1, 0)
    ax[1].set_ylabel("depth")
    ax[1].set_xlabel("cells")
    ax[1].set_title(f"Section {lab}: all {what}")
    here = [s for s in order if (c["Subclass"] == s).sum() >= 5]
    for i, s in enumerate(here):
        d = c.loc[c["Subclass"] == s, col].to_numpy()
        jit = i + rng.uniform(-0.35, 0.35, len(d))
        ax[2].scatter(jit, d, s=1.2, color=colour[s], alpha=0.5, rasterized=True)
        ax[2].plot([i - 0.4, i + 0.4], [np.median(d)] * 2, color="k", lw=1.2)
    ax[2].set_xticks(range(len(here)))
    ax[2].set_xticklabels(here, rotation=60, ha="right", fontsize=7)
    ax[2].set_ylim(1, 0)
    ax[2].set_ylabel("depth")
    ax[2].set_title(f"Section {lab}: per subclass (black = median)")
    for a_ in (ax[1], ax[2]):
        for e in edges:
            a_.axhline(e, color="0.3", ls="--", lw=0.7)


def fig_sections(cells: pd.DataFrame, col: str, n: int, seed: int, path: Path, neurons: bool = False):
    """neurons=True: only neuronal subclasses, excitatory in layer order then
    inhibitory by pooled median depth; same sections as with neurons=False."""
    ok = cells[cells[col].notna()]
    pick = pick_sections(ok, n, seed)
    edges = layer_edges(ok, col)
    rng = np.random.default_rng(seed)
    what = "neurons" if neurons else "cells"
    if neurons:
        ok = ok[ok["Subclass"].isin(EXC + INH)]
    order = subclass_order(ok, col, neurons)
    cmap = plt.get_cmap("tab20")
    colour = {s: cmap(i % 20) for i, s in enumerate(order)}
    fig, ax = plt.subplots(len(pick), 3, figsize=(20, 6.2 * len(pick)),
                           gridspec_kw={"width_ratios": [1.1, 0.8, 1.3]}, squeeze=False)
    for r, sec in enumerate(pick):
        draw_section_row(fig, ax[r], ok[ok["section"] == sec], col, chr(ord("A") + r), what, order,
                         colour, edges, rng)
    fig.suptitle(f"Cortical depth ({col}); dashed = layer edges from SEA-AD layer medians", y=1.0)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_all_sections_neurons(cells: pd.DataFrame, col: str, seed: int, out: Path, numbering: Path | None = None,
                             params: dict | None = None):
    """Figure 2b for every section with a depth: one page per section in
    neurons_all_sections.pdf and one PNG each in neurons_all_sections/.
    Sections are numbered 01, 02, ... in sorted order; no ids are shown."""
    from matplotlib.backends.backend_pdf import PdfPages
    ok = cells[cells[col].notna()]
    edges = layer_edges(ok, col)
    nok = ok[ok["Subclass"].isin(EXC + INH)]
    order = subclass_order(nok, col, True)
    cmap = plt.get_cmap("tab20")
    colour = {s: cmap(i % 20) for i, s in enumerate(order)}
    rng = np.random.default_rng(seed)
    secs = sorted(nok["section"].unique())
    labels = {sec: f"{k:02d}" for k, sec in enumerate(secs, start=1)}
    if numbering is not None:
        # keep the numbers of an earlier review; sections new in this run follow on
        old = pd.read_csv(numbering / "cells.csv.gz", usecols=["section", "Subclass", col])
        old_secs = sorted(old.loc[old["Subclass"].isin(EXC + INH) & old[col].notna(), "section"].unique())
        labels = {sec: f"{k:02d}" for k, sec in enumerate(old_secs, start=1)}
        for sec in secs:
            if sec not in labels:
                labels[sec] = f"{len(labels) + 1:02d} (new)"
        secs = sorted(secs, key=lambda x: int(labels[x][:2]))
    pdir = out / "neurons_all_sections"
    pdir.mkdir(parents=True, exist_ok=True)
    with PdfPages(out / "neurons_all_sections.pdf") as pdf:
        for k, sec in enumerate(secs, start=1):
            lab = labels[sec]
            fig, ax = plt.subplots(1, 3, figsize=(20, 6.6), gridspec_kw={"width_ratios": [1.1, 0.8, 1.3]})
            brd = None
            if params is not None:
                p = {k: v for k, v in params.items() if k != "px"}
                brd = section_borders(cells[cells["section"] == sec], p, params.get("px", 25.0))
            draw_section_row(fig, ax, nok[nok["section"] == sec], col, lab, "neurons", order, colour, edges, rng, brd)
            fig.suptitle(f"Section {lab}: neuronal subclasses along depth ({col}); "
                         "dashed = layer edges", y=1.0)
            fig.tight_layout()
            pdf.savefig(fig, dpi=110)
            fig.savefig(pdir / f"section_{lab}.png", dpi=100)
            plt.close(fig)
    return len(secs)


def pick_sections(ok: pd.DataFrame, n: int, seed: int) -> list:
    counts = ok.groupby("section").size()
    secs = sorted(counts[counts >= 2000].index)
    return sorted(np.random.default_rng(seed).choice(secs, size=min(n, len(secs)), replace=False))


def fig_neuron_heatmap(cells: pd.DataFrame, col: str, n: int, seed: int, path: Path, bins: int = 40):
    """Neuronal subclasses x depth bins; colour = share of the subclass's cells
    in that bin (each row sums to 1). Cortex cells only (WM cells left out).
    First panel pooled over all sections, then the same sections A, B, ... as
    depth_sections.png."""
    ok = cells[cells[col].notna()]
    cx = ok[~ok["in_wm"].astype(bool)] if "in_wm" in ok else ok
    inh = [s for s in cx.loc[cx["Subclass"].isin(INH)].groupby("Subclass")[col].median().sort_values().index]
    rows = [s for s in EXC if s in set(cx["Subclass"])] + inh
    edges = layer_edges(ok, col)
    panels = [("All sections", cx)] + [(f"Section {chr(ord('A') + i)}", cx[cx["section"] == s])
                                      for i, s in enumerate(pick_sections(ok, n, seed))]
    fig, ax = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 7.5), sharey=True, squeeze=False)
    ax = ax[0]
    be = np.linspace(0, 1, bins + 1)
    for a, (title, d) in zip(ax, panels):
        m = np.full((len(rows), bins), np.nan)
        for i, s in enumerate(rows):
            v = d.loc[d["Subclass"] == s, col].to_numpy()
            if len(v) >= 10:
                h, _ = np.histogram(v, bins=be)
                m[i] = h / h.sum()
        im = a.imshow(m, aspect="auto", cmap="magma", extent=[0, 1, len(rows) - 0.5, -0.5],
                      vmin=0, vmax=np.nanquantile(m, 0.99) if np.isfinite(m).any() else 1, interpolation="nearest")
        for e in edges:
            a.axvline(e, color="w", ls="--", lw=0.8)
        a.axhline(len([r for r in rows if r in EXC]) - 0.5, color="c", lw=1.2)
        a.set_title(f"{title} (n={len(d[d['Subclass'].isin(rows)]):,})", fontsize=10)
        a.set_xlabel("depth (0 pia, 1 WM)")
        a.set_yticks(range(len(rows)))
        a.set_yticklabels(rows, fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.015, label="share of the subclass's cells")
    fig.suptitle(f"Neuronal subclasses along cortical depth ({col}); excitatory above the cyan line, "
                 "inhibitory below; dashed = layer edges; grey rows = fewer than 10 cells", fontsize=10)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def fig_tissue_layers(cells: pd.DataFrame, col: str, n: int, seed: int, path: Path):
    """The measured MERFISH positions of the same sections A, B, ..., with only
    the excitatory (layer-defining) subclasses coloured; every other cell grey.
    No computed depth involved: this is the raw tissue to judge the depth by."""
    pick = pick_sections(cells[cells[col].notna()], n, seed)
    colours = dict(zip(EXC, ["#e41a1c", "#ff7f00", "#4daf4a", "#984ea3", "#a65628",
                             "#377eb8", "#17becf", "#f781bf", "#000000"]))
    ncol = 2
    nrow = int(np.ceil(len(pick) / ncol))
    fig, ax = plt.subplots(nrow, ncol, figsize=(9 * ncol, 7.5 * nrow), squeeze=False)
    for k, sec in enumerate(pick):
        a = ax[k // ncol, k % ncol]
        c = cells[cells["section"] == sec]
        rest = c[~c["Subclass"].isin(EXC)]
        a.scatter(rest["y"], rest["x"], s=0.5, c="0.85", lw=0, rasterized=True)
        for sname in EXC:
            m = c[c["Subclass"] == sname]
            if len(m):
                a.scatter(m["y"], m["x"], s=2.5, c=colours[sname], lw=0, alpha=0.85, rasterized=True,
                          label=f"{sname} ({len(m):,})")
        a.invert_yaxis()
        a.set_aspect("equal")
        a.set_xticks([])
        a.set_yticks([])
        a.set_title(f"Section {chr(ord('A') + k)}: measured positions, excitatory neurons coloured", fontsize=10)
        a.legend(markerscale=4, fontsize=7, loc="best", frameon=False)
    for k in range(len(pick), nrow * ncol):
        ax[k // ncol, k % ncol].axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--validation", type=Path)
    ap.add_argument("--col", default="depth_norm")
    ap.add_argument("--n-sections", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--all-sections", action="store_true", help="also figure 2b for every section (PDF + PNGs)")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--numbering-run", type=Path, help="keep section numbers of this earlier run (review numbers)")
    ap.add_argument("--borders", action="store_true",
                    help="draw the inferred pia and white-matter border on the all-sections maps "
                         "(recomputed with the run's params.json)")
    a = ap.parse_args()
    params = None
    if a.borders:
        import json, sys
        sys.path.insert(0, str(Path(__file__).parent))
        params = json.loads((a.run / "params.json").read_text())
    out = a.out or a.run / "validation_plots"
    out.mkdir(parents=True, exist_ok=True)
    cols = ["merfish_cell", "section", "Donor ID", "x", "y", "Subclass", "Layer annotation", "in_wm",
            "Normalized depth from pia", "depth_distance", "depth_laplace", a.col]
    cells = pd.read_csv(a.run / "cells.csv.gz", usecols=list(dict.fromkeys(cols)), index_col="merfish_cell")
    cells.index = cells.index.astype(str)
    fig_error(cells, a.validation, a.col, out / "depth_error.png")
    fig_tissue_layers(cells, a.col, a.n_sections, a.seed, out / "tissue_excitatory_layers.png")
    fig_neuron_heatmap(cells, a.col, a.n_sections, a.seed, out / "depth_heatmap_neurons.png")
    fig_sections(cells, a.col, a.n_sections, a.seed, out / "depth_sections.png")
    fig_sections(cells, a.col, a.n_sections, a.seed, out / "depth_sections_neurons.png", neurons=True)
    if a.all_sections:
        print("all-sections pages:", fig_all_sections_neurons(cells, a.col, a.seed, out, a.numbering_run, params))
    print("wrote", out)


if __name__ == "__main__":
    main()
