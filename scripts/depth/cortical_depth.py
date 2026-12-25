"""Cortical depth for every MERFISH cell, from the section's own geometry.

SEA-AD annotated depth from pia on about 20% of MERFISH cells (one strip per
section). This script computes depth for all cells of a section and checks it
against that strip.

Per section:
  1. Raster the cells onto a grid (``--px`` µm pixels); tissue = smoothed
     cell density above a threshold.
  2. White matter (WM) = tissue where oligodendrocytes dominate the local mix.
     Cortex = tissue minus WM.
  3. Pia = tissue edge with no excitatory neuron close by (layer 1 is free of
     them) and layer 2/3 IT neurons as the nearest excitatory cells. Other
     tissue edges are cut edges.
  4. Two depths, both 0 at pia and 1 at the WM border:
       laplace   solve the Laplace equation on the cortex mask (Dirichlet 0/1
                 on pia/WM, zero flux across cut edges); smooth, layer-like
                 level sets that never cross.
       distance  d_pia / (d_pia + d_wm) with straight-line distances.
     ``depth_um`` is the straight distance to pia, in µm.
  5. ``depth_norm`` = the primary method (``--primary``, default laplace:
     equidistant lost to it against SEA-AD's strip on curved sections, run
     v4). Sections without a WM border get no depth (NaN).

Cells in WM get depth 1 (laplace and distance). Cells in a cortex component that
does not touch both pia and WM get NaN.

Writes <out>/cells.parquet-like CSV (one row per cell) and
<out>/sections.csv (one row per section: found boundaries, agreement with the
SEA-AD strip).

Usage:
    python scripts/depth/cortical_depth.py --out output/depth --sections S1 S2
    python scripts/depth/cortical_depth.py --out output/depth            # all
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger(__name__)

MERFISH = Path("/tudelft.net/staff-umbrella/ScReNI/bsc-screni/data/seaad_spatial/"
               "SEAAD_MTG_MERFISH.2024-12-11.h5ad")
OBS_COLS = ["Donor ID", "Section", "Class", "Subclass", "Depth from pia",
            "Normalized depth from pia", "Layer annotation", "Genes detected",
            "Continuous Pseudo-progression Score", "Number of spots", "Supertype",
            "Supertype confidence"]
EXCIT = "Neuronal: Glutamatergic"
UPPER = "L2/3 IT"
OLIGO = "Oligodendrocyte"
CORTEX_LAYERS = ["L1", "L2/3", "L4", "L5", "L6"]


# ---------------------------------------------------------------- loading
def _read_elem(g):
    try:
        from anndata.io import read_elem
    except ImportError:
        from anndata.experimental import read_elem
    return read_elem(g)


def load_cells(path: Path = MERFISH) -> pd.DataFrame:
    """obs columns + spatial coords, one row per cell, duplicates dropped."""
    with h5py.File(path, "r") as f:
        obs = _read_elem(f["obs"])
        xy = np.asarray(f["obsm"]["spatial"][:])
    df = obs[OBS_COLS].copy()
    df["x"], df["y"] = xy[:, 0].astype(float), xy[:, 1].astype(float)
    for c in ("Donor ID", "Section", "Class", "Subclass", "Layer annotation"):
        df[c] = df[c].astype(str)
    # same rule as screni.cell2map.data.drop_duplicate_cells: per (donor, x, y)
    # keep the copy with whole-number 'Genes detected'
    gd = df["Genes detected"].to_numpy(float)
    key = pd.DataFrame({"d": df["Donor ID"].to_numpy(), "x": df["x"].to_numpy(),
                        "y": df["y"].to_numpy(), "frac": ~np.isclose(gd, np.round(gd)),
                        "i": np.arange(len(df))})
    keep = np.sort(key.sort_values(["frac", "i"]).drop_duplicates(["d", "x", "y"])["i"].to_numpy())
    log.info("loaded %d cells, dropped %d duplicates", len(df), len(df) - len(keep))
    return df.iloc[keep]


# ---------------------------------------------------------------- geometry
def raster(xy: np.ndarray, px: float, pad: float):
    lo = xy.min(0) - pad
    shape = tuple(np.ceil((xy.max(0) + pad - lo) / px).astype(int) + 1)
    ij = np.floor((xy - lo) / px).astype(int)
    return lo, shape, ij


def density(ij, shape, sigma, weights=None):
    h = np.zeros(shape)
    np.add.at(h, (ij[:, 0], ij[:, 1]), 1.0 if weights is None else weights)
    return ndimage.gaussian_filter(h, sigma)


def otsu(v, bins=64):
    h, e = np.histogram(v, bins=bins, range=(0, 1))
    c = (e[:-1] + e[1:]) / 2
    w0 = np.cumsum(h); w1 = w0[-1] - w0
    m0 = np.cumsum(h * c) / np.maximum(w0, 1)
    m1 = (np.sum(h * c) - np.cumsum(h * c)) / np.maximum(w1, 1)
    return float(c[np.argmax(w0 * w1 * (m0 - m1) ** 2)])


def largest(mask, min_frac=0.0):
    lab, n = ndimage.label(mask)
    if n == 0:
        return mask
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    keep = [i + 1 for i, s in enumerate(sizes) if s >= max(sizes.max() * min_frac, 1)]
    return np.isin(lab, keep)


def close_along(seg, curve, k):
    """Morphological closing of seg along a thin curve: grow k pixels along
    the curve, then shrink k pixels from the ends. Gaps up to 2k pixels
    between two pieces are filled; free ends end where they were."""
    if k <= 0 or not seg.any():
        return seg
    s = seg.copy()
    for _ in range(k):
        s = (ndimage.binary_dilation(s, structure=np.ones((3, 3))) & curve) | s
    for _ in range(k):
        s = s & ~ndimage.binary_dilation(curve & ~s, structure=np.ones((3, 3))) | seg
    return s


def edge(mask):
    return mask & ~ndimage.binary_erosion(mask, border_value=0)


def boundaries(cells: pd.DataFrame, px: float, p: dict):
    xy = cells[["x", "y"]].to_numpy()
    lo, shape, ij = raster(xy, px, pad=4 * px)
    s = p["sigma_um"] / px
    dens = density(ij, shape, s)
    cell_area_density = dens.max()
    tissue = dens > p["tissue_frac"] * np.percentile(dens[dens > 0], 90)
    tissue = ndimage.binary_closing(tissue, iterations=2)
    tissue = ndimage.binary_fill_holes(tissue)
    tissue = largest(tissue, min_frac=0.2)

    oligo = density(ij, shape, p["mix_sigma_um"] / px,
                    weights=(cells["Subclass"].to_numpy() == OLIGO).astype(float))
    allc = density(ij, shape, p["mix_sigma_um"] / px)
    frac = np.divide(oligo, allc, out=np.zeros_like(oligo), where=allc > 1e-9)
    # WM: few excitatory neurons and oligodendrocytes above a per-section
    # (Otsu) threshold. A fixed 60% cut found only islands in some donors.
    exd = density(ij, shape, p["mix_sigma_um"] / px,
                  weights=(cells["Class"].to_numpy() == EXCIT).astype(float))
    ex_frac = np.divide(exd, allc, out=np.zeros_like(exd), where=allc > 1e-9)
    # Low excitatory share OR low excitatory density: in sparse white matter a
    # few scattered L6 cells push the share over the cut while the density
    # stays far below the cortex (v2 found only WM islands in such sections).
    ex_rel = exd / max(np.percentile(exd[tissue], 90), 1e-9) if tissue.any() else np.zeros_like(exd)
    cand = tissue & ((ex_frac < p["wm_ex_frac"]) | (ex_rel < p["wm_ex_dens_rel"]))
    thr = otsu(frac[cand]) if cand.sum() > 50 else p["wm_oligo_frac"]
    thr = float(np.clip(thr, p["wm_thr_min"], p["wm_thr_max"]))
    wm = cand & (frac > thr)
    wm = ndimage.binary_opening(wm, iterations=1)
    wm = largest(wm, min_frac=0.25) if wm.sum() * px * px >= p["wm_min_area_um2"] else np.zeros_like(wm)
    cortex = tissue & ~wm

    # WM border: cortex pixels next to WM
    wm_b = cortex & ndimage.binary_dilation(wm)
    # pia: tissue edge, away from WM, with layer 1 between it and the first
    # excitatory neurons, and those neurons mostly L2/3 IT
    t_edge = edge(tissue) & cortex & ~ndimage.binary_dilation(wm, iterations=int(p["pia_wm_gap_um"] / px))
    # Sulci: two banks of cortex whose layer 1 touch, with a sparse strip of
    # meninges and glia between them. Closing and hole filling make that strip
    # part of the tissue, so it has no edge and no pia is drawn. A low-excitatory
    # patch that is not white matter and is mostly enclosed by tissue is taken
    # as a sulcus; its midline (ridge of the distance to its border) becomes a
    # pia candidate and goes through the same layer-1 / L2/3 test below.
    sulc_mid = np.zeros_like(tissue)
    if p.get("sulcus_pia", 0) > 0:
        far_wm = ~ndimage.binary_dilation(wm, iterations=max(1, int(p["pia_wm_gap_um"] / px)))
        lab, n = ndimage.label(cand & ~wm & far_wm & (frac <= thr))
        outside = ndimage.binary_dilation(~tissue)
        for k in range(1, n + 1):
            m = lab == k
            if m.sum() * px * px < p["sulcus_min_area_um2"]:
                continue
            b = edge(m)
            if (b & outside).sum() / max(b.sum(), 1) > p["sulcus_max_outside"]:
                continue
            dt = ndimage.distance_transform_edt(m)
            ridge = m & (dt >= ndimage.maximum_filter(dt, size=3)) & (dt > 1)
            sulc_mid |= ridge
        t_edge = t_edge | sulc_mid
    ex = cells["Class"].to_numpy() == EXCIT
    pia = np.zeros_like(tissue)
    if ex.sum() >= 20 and t_edge.any():
        tree = cKDTree(xy[ex])
        e_ij = np.argwhere(t_edge)
        e_xy = lo + (e_ij + 0.5) * px
        dist, _ = tree.query(e_xy)
        upper = (cells["Subclass"].to_numpy()[ex] == UPPER)
        if p.get("pia_upper_k", 0) > 0:
            # the k nearest excitatory neurons, however far: a frayed or thick
            # layer 1 can have none within a fixed radius
            _, nn = tree.query(e_xy, k=int(min(p["pia_upper_k"], ex.sum())))
            up_frac = upper[np.atleast_2d(nn)].mean(axis=1) if nn.ndim > 1 else upper[nn].astype(float)
        else:
            nb = tree.query_ball_point(e_xy, p["pia_upper_radius_um"])
            up_frac = np.array([upper[n].mean() if len(n) else 0.0 for n in nb])
        ok = (dist > p["pia_l1_min_um"]) & (up_frac > p["pia_upper_frac"])
        if p.get("pia_smooth_um", 0) > 0:
            # decide per stretch of edge, not per pixel: the share of edge
            # pixels within pia_smooth_um (on the same connected edge) that
            # pass the test; pia where most of the stretch passes
            lab_e, _ = ndimage.label(t_edge, structure=np.ones((3, 3)))
            comp = lab_e[e_ij[:, 0], e_ij[:, 1]]
            sm = np.zeros(len(ok))
            for k in np.unique(comp):
                m = np.flatnonzero(comp == k)
                t = cKDTree(e_xy[m])
                nb = t.query_ball_point(e_xy[m], p["pia_smooth_um"])
                okm = ok[m].astype(float)
                sm[m] = [okm[n].mean() for n in nb]
            ok = sm > 0.5
        pia[tuple(e_ij[ok].T)] = True
        pia = ndimage.binary_dilation(pia) & t_edge
        pia = largest(pia, min_frac=p.get("pia_keep_frac", 0.15))
        if p.get("pia_close_um", 0) > 0:
            pia = close_along(pia, t_edge, int(round(p["pia_close_um"] / (2 * px))))
    return dict(lo=lo, shape=shape, ij=ij, tissue=tissue, wm=wm, cortex=cortex, wm_thr=thr,
                pia=pia, wm_b=wm_b, px=px, dens_max=cell_area_density)


def laplace(g):
    """phi = 0 on pia, 1 on WM border, zero flux elsewhere; NaN off-domain."""
    cortex, pia, wmb = g["cortex"], g["pia"], g["wm_b"] & ~g["pia"]
    phi = np.full(cortex.shape, np.nan)
    lab, n = ndimage.label(cortex)
    good = [i for i in range(1, n + 1)
            if pia[lab == i].any() and wmb[lab == i].any()]
    dom = np.isin(lab, good)
    if not dom.any():
        return phi
    unk = dom & ~pia & ~wmb
    idx = -np.ones(cortex.shape, int)
    idx[unk] = np.arange(unk.sum())
    rows, cols, vals = [], [], []
    diag = np.zeros(unk.sum())
    b = np.zeros(unk.sum())
    ui = np.argwhere(unk)
    me = idx[unk]
    H, W = cortex.shape
    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        ni, nj = ui[:, 0] + di, ui[:, 1] + dj
        inb = (ni >= 0) & (ni < H) & (nj >= 0) & (nj < W)
        ni_c, nj_c = np.clip(ni, 0, H - 1), np.clip(nj, 0, W - 1)
        in_dom = inb & dom[ni_c, nj_c]
        nu = in_dom & unk[ni_c, nj_c]
        diag += in_dom
        rows.append(me[nu]); cols.append(idx[ni_c[nu], nj_c[nu]]); vals.append(-np.ones(nu.sum()))
        b += (in_dom & wmb[ni_c, nj_c]).astype(float)
    A = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(len(me), len(me))) + sparse.diags(diag)
    phi[unk] = spsolve(A.tocsc(), b)
    phi[pia & dom] = 0.0
    phi[wmb & dom] = 1.0
    return phi


def streamline_depth(phi, px, step=0.5, max_steps=800):
    """Jones et al. (2000): follow the gradient of phi from each pixel to pia
    (downhill) and to the WM border (uphill); normalized depth = L_pia /
    (L_pia + L_wm) and thickness = L_pia + L_wm (µm). Returns three arrays."""
    dom = np.isfinite(phi)
    # Fill off-domain pixels with the nearest in-domain phi before taking the
    # gradient. Filling with 0 made the gradient on the outer pixel ring (WM
    # border, cut edges) point out of the domain, so streamlines from deep
    # cells stopped at once and those cells got depth ~0.
    _, (ni, nj) = ndimage.distance_transform_edt(~dom, return_indices=True)
    f = phi[ni, nj]
    gi, gj = np.gradient(f)
    gi[~dom] = 0; gj[~dom] = 0
    pts = np.argwhere(dom).astype(float)
    H, W = phi.shape

    def sample(a, p):
        i = np.clip(np.round(p[:, 0]).astype(int), 0, H - 1)
        j = np.clip(np.round(p[:, 1]).astype(int), 0, W - 1)
        return a[i, j], i, j

    def trace(sign, target):
        p = pts.copy()
        length = np.zeros(len(p))
        alive = np.ones(len(p), bool)
        for _ in range(max_steps):
            if not alive.any():
                break
            q = p[alive]
            vi, _, _ = sample(gi, q)
            vj, _, _ = sample(gj, q)
            n = np.hypot(vi, vj)
            stuck = n < 1e-12
            d = np.stack([vi, vj], 1) / np.where(n, n, 1)[:, None] * sign
            q2 = q + step * d
            v2, i2, j2 = sample(f, q2)
            inside = dom[i2, j2]
            done = stuck | ~inside | ((v2 <= 1e-3) if target == 0 else (v2 >= 1 - 1e-3))
            q2[~inside] = q[~inside]
            p[alive] = q2
            length[np.flatnonzero(alive)] += np.where(inside & ~stuck, step, 0.0)
            alive[np.flatnonzero(alive)[done]] = False
        return length * px

    L0 = trace(-1.0, 0)
    L1 = trace(+1.0, 1)
    norm = np.full(phi.shape, np.nan); thick = np.full(phi.shape, np.nan); lp = np.full(phi.shape, np.nan)
    idx = tuple(np.argwhere(dom).T)
    tot = L0 + L1
    norm[idx] = np.divide(L0, tot, out=np.full_like(L0, np.nan), where=tot > 0)
    thick[idx] = tot
    lp[idx] = L0
    return norm, thick, lp


def distance_ratio(g):
    px = g["px"]
    d_pia = ndimage.distance_transform_edt(~g["pia"]) * px if g["pia"].any() else None
    d_wm = ndimage.distance_transform_edt(~g["wm_b"]) * px if g["wm_b"].any() else None
    ratio = None
    if d_pia is not None and d_wm is not None:
        ratio = d_pia / np.maximum(d_pia + d_wm, 1e-9)
    return d_pia, d_wm, ratio


# ---------------------------------------------------------------- per section
def section_depth(cells: pd.DataFrame, px: float, p: dict):
    g = boundaries(cells, px, p)
    phi = laplace(g)
    # path budget in µm, not pixels, so finer grids are not cut short
    s_norm, s_thick, s_len = streamline_depth(phi, px, max_steps=max(800, int(np.ceil(10000 / (0.5 * px)))))
    curv = isoline_curvature(phi, px)
    d_pia, d_wm, ratio = distance_ratio(g)
    i, j = g["ij"][:, 0], g["ij"][:, 1]
    in_wm = g["wm"][i, j]
    out = pd.DataFrame(index=cells.index)
    out["depth_laplace"] = np.where(in_wm, 1.0, s_norm[i, j])
    out["depth_laplace_phi"] = np.where(in_wm, 1.0, phi[i, j])
    out["depth_laplace_um"] = np.where(in_wm, np.nan, s_len[i, j])
    out["thickness_laplace_um"] = np.where(in_wm, np.nan, s_thick[i, j])
    out["depth_distance"] = np.where(in_wm, 1.0, ratio[i, j]) if ratio is not None else np.nan
    out["depth_um"] = d_pia[i, j] if d_pia is not None else np.nan
    out["thickness_um"] = (d_pia + d_wm)[i, j] if ratio is not None else np.nan
    out.loc[in_wm, "thickness_um"] = np.nan
    out["in_wm"] = in_wm
    out["curvature_per_mm"] = np.where(in_wm, np.nan, curv[i, j])
    info = dict(px=px, wm_thr=g["wm_thr"], tissue_mm2=g["tissue"].sum() * px * px / 1e6,
                wm_mm2=g["wm"].sum() * px * px / 1e6,
                pia_mm=g["pia"].sum() * px / 1e3, wm_border_mm=g["wm_b"].sum() * px / 1e3,
                frac_cells_with_laplace=float(np.isfinite(out["depth_laplace"]).mean()))
    return out, info, g, phi


def isoline_curvature(phi, px, smooth_px=None):
    """Curvature of the depth lines (1/mm): divergence of the unit gradient
    of a lightly smoothed phi. Near 0 in straight cortex; large where the
    layers bend (gyral crowns, sulcal fundi). NaN off the domain."""
    dom = np.isfinite(phi)
    if not dom.any():
        return np.full(phi.shape, np.nan)
    _, (ni, nj) = ndimage.distance_transform_edt(~dom, return_indices=True)
    f = ndimage.gaussian_filter(phi[ni, nj], smooth_px or max(1.0, 100.0 / px))
    gi, gj = np.gradient(f)
    n = np.hypot(gi, gj)
    n[n < 1e-12] = np.nan
    k = np.gradient(gi / n, axis=0) + np.gradient(gj / n, axis=1)
    k = k / (px / 1000.0)
    k[~dom] = np.nan
    return k


def iso_fit(x, y, bins=40):
    """Monotone map from x to y, robust to skewed tails: median y in
    quantile bins of x, then isotonic over the bin medians. Returns (xp, fp)
    for np.interp."""
    from scipy.optimize import isotonic_regression
    q = np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)))
    k = np.clip(np.searchsorted(q, x, side="right") - 1, 0, len(q) - 2)
    xs, ys, ws = [], [], []
    for i in range(len(q) - 1):
        m = k == i
        if m.sum():
            xs.append(np.median(x[m])); ys.append(np.median(y[m])); ws.append(m.sum())
    xs, ys, ws = map(np.asarray, (xs, ys, ws))
    o = np.argsort(xs)
    return xs[o], isotonic_regression(ys[o], weights=ws[o]).x


def agreement(cells: pd.DataFrame, dep: pd.DataFrame, seed: int = 0) -> dict:
    """Agreement with SEA-AD's strip, raw and after calibrating on half of it.

    The strip cells are split in two halves at random. Calibration (isotonic
    for normalized depth, linear for µm) is fitted on one half and scored on
    the other, so the calibrated numbers are out-of-sample. Adds the
    calibrated columns to ``dep`` for every cell of the section.
    """
    truth_n = cells["Normalized depth from pia"].to_numpy(float)
    truth_u = cells["Depth from pia"].to_numpy(float)
    ann = cells["Layer annotation"].isin(CORTEX_LAYERS).to_numpy() & np.isfinite(truth_n)
    rng = np.random.default_rng(seed)
    train = ann & (rng.random(len(cells)) < 0.5)
    test = ann & ~train
    res = {"n_annotated_cortex": int(ann.sum())}

    def score(name, v, truth, mask):
        ok = mask & np.isfinite(v)
        if ok.sum() < 30:
            return
        e = v[ok] - truth[ok]
        res[f"{name}_n"] = int(ok.sum())
        res[f"{name}_spearman"] = float(spearmanr(v[ok], truth[ok])[0])
        res[f"{name}_mae"] = float(np.median(np.abs(e)))
        res[f"{name}_bias"] = float(np.median(e))

    for m in ("depth_laplace", "depth_laplace_phi", "depth_distance"):
        v = dep[m].to_numpy(float)
        score(m, v, truth_n, test)
        ok = train & np.isfinite(v)
        if ok.sum() >= 30:
            cal = np.interp(v, *iso_fit(v[ok], truth_n[ok]))
            cal[~np.isfinite(v)] = np.nan
            dep[m + "_cal"] = cal
            score(m + "_cal", cal, truth_n, test)
    for m in ("depth_um", "depth_laplace_um"):
        v = dep[m].to_numpy(float)
        score(m, v, truth_u, test)
        ok = train & np.isfinite(v)
        if ok.sum() >= 30:
            # monotone map fitted on the training half (a straight line was a
            # poor model: the relation bends where the strip is oblique)
            cal = np.interp(v, *iso_fit(v[ok], truth_u[ok]))
            cal[~np.isfinite(v)] = np.nan
            dep[m + "_cal"] = cal
            score(m + "_cal", cal, truth_u, test)
    # SEA-AD measures depth along a straight strip; their implied thickness
    t = ann & (truth_n > 0.2)
    if t.sum() >= 30:
        res["seaad_thickness_um"] = float(np.median(truth_u[t] / truth_n[t]))
        res["our_thickness_um"] = float(np.nanmedian(dep["thickness_laplace_um"].to_numpy(float)[t]))
    return res


# v7 (2026-12-25): wm_ex_dens_rel 0.1 -> 0.2 and pia_l1_min_um 60 -> 120 chosen
# on the tune donors of the sensitivity run (test-donor strip error 0.054 ->
# 0.035); sulcus_pia and pia_upper_k on after Duco's review of all sections
# (pia missing in sulci and along frayed layer 1).
# v8 final (2026-12-25, Duco): pia decided per 250 µm stretch of edge, and gaps
# up to 1 mm between pia pieces bridged (a cut edge spans the full cortex,
# 3-4 mm, so a short gap is damaged layer 1). Pia pieces per section 29 -> 2;
# strip error unchanged (0.043).
DEFAULTS = dict(sigma_um=40, tissue_frac=0.08, mix_sigma_um=100, wm_oligo_frac=0.5,
                wm_ex_frac=0.05, wm_ex_dens_rel=0.2, wm_thr_min=0.3, wm_thr_max=0.7,
                wm_min_area_um2=0.2e6, pia_wm_gap_um=300, pia_l1_min_um=120,
                pia_upper_radius_um=400, pia_upper_frac=0.5,
                pia_keep_frac=0.15, sulcus_pia=1, sulcus_min_area_um2=0.05e6,
                sulcus_max_outside=0.3, pia_upper_k=20, pia_close_um=1000, pia_smooth_um=250)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merfish", type=Path, default=MERFISH)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sections", nargs="*")
    ap.add_argument("--every", type=int, default=1, help="take every n-th section (pilot)")
    ap.add_argument("--px", type=float, default=25.0)
    ap.add_argument("--plots", action="store_true", help="save a PNG per section")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override a DEFAULTS parameter, e.g. wm_ex_frac=0.1 (sensitivity runs)")
    ap.add_argument("--primary", choices=["distance", "laplace"], default="laplace",
                    help="method copied into depth_norm (the other stays as a robustness column)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    params = dict(DEFAULTS)
    for kv in args.set:
        k, v = kv.split("=", 1)
        if k not in params:
            raise SystemExit(f"unknown parameter {k}; known: {sorted(params)}")
        params[k] = float(v)
    log.info("parameters: px=%s %s", args.px, params)
    (args.out / "params.json").write_text(json.dumps(dict(px=args.px, **params), indent=2))
    cells = load_cells(args.merfish)
    secs = args.sections or sorted(cells["Section"].unique())[::args.every]
    rows, parts = [], []
    for s in secs:
        t0 = time.time()
        c = cells[cells["Section"] == s]
        dep, info, g, phi = section_depth(c, args.px, params)
        info.update(agreement(c, dep))
        info.update(section=s, donor=c["Donor ID"].iloc[0], n_cells=len(c),
                    seconds=round(time.time() - t0, 1))
        rows.append(info)
        dep["section"] = s
        parts.append(dep)
        log.info("%s: %s", s, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in info.items()})
        if args.plots:
            plot_section(c, dep, g, phi, args.out / "plots" / f"{s}.png")
    allc = pd.concat(parts)
    allc = allc.join(cells[["x", "y", "Donor ID", "Subclass", "Layer annotation", "Depth from pia",
                            "Normalized depth from pia", "Continuous Pseudo-progression Score",
                            "Number of spots", "Supertype", "Supertype confidence"]])
    secdf = pd.DataFrame(rows)
    allc = add_depth_norm(allc, args.primary)
    secdf["depth_source"] = secdf["section"].map(allc.groupby("section")["depth_source"].agg(
        lambda v: v.mode().iat[0] if v.notna().any() else "none"))
    secdf.to_csv(args.out / "sections.csv", index=False)
    allc.index.name = "merfish_cell"
    allc.to_csv(args.out / "cells.csv.gz")
    log.info("wrote %d cells, %d sections to %s", len(allc), len(rows), args.out)


def add_depth_norm(allc: pd.DataFrame, primary: str = "laplace") -> pd.DataFrame:
    """depth_norm: the primary depth, ``depth_laplace`` (the default) or
    ``depth_distance`` (equidistant). Sections without a white-matter border get
    no depth and are left out downstream: there is no pia-only fallback.
    depth_source names the method, or "none"."""
    col = f"depth_{primary}"
    allc["depth_norm"] = allc[col]
    allc["depth_source"] = np.where(allc[col].notna(), primary, "none")
    return allc


def plot_section(c, dep, g, phi, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(18, 6))
    ext = [g["lo"][1], g["lo"][1] + g["shape"][1] * g["px"], g["lo"][0] + g["shape"][0] * g["px"], g["lo"][0]]
    ax[0].imshow(g["tissue"] * 1 + g["wm"] * 2 + g["pia"] * 3 + g["wm_b"] * 4, extent=ext, cmap="tab10", interpolation="nearest")
    ax[0].set_title("tissue / WM / pia / WM border")
    ax[1].imshow(phi, extent=ext, cmap="viridis", interpolation="nearest")
    ax[1].set_title("Laplace depth")
    v = c["Normalized depth from pia"].to_numpy(float)
    m = np.isfinite(v)
    ax[2].scatter(c["y"][m], c["x"][m], c=dep["depth_laplace"][m] - v[m], s=1, cmap="coolwarm", vmin=-0.3, vmax=0.3)
    ax[2].invert_yaxis()
    ax[2].set_title("Laplace minus SEA-AD (strip cells)")
    for a in ax:
        a.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    main()
