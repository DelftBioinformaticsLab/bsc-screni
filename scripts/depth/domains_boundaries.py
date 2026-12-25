"""Pia and white-matter border from tissue domains (challenger to the rules in
cortical_depth.boundaries).

The section is treated as an image with one channel per cell type:
  1. Per pixel, the cell-type mix in a narrow and a wide Gaussian window
     (own surroundings + wider neighbourhood, the idea behind BANKSY,
     Singhal et al. 2024), plus the local density of excitatory neurons.
  2. k-means on those features, fitted on pixels pooled over the tune donors
     only, gives K domains. SEA-AD's strip is not used here.
  3. Each domain is named from its mean mix: white matter, layer 1 / meninges
     or cortex (name_domains).
  4. WM border = edge of the white-matter domain. Pia = where the layer-1
     domain meets the outside, and, inside a sulcus, the line halfway between
     its two banks: pixels where the nearest cortex switches from one bank to
     the other (midline).
The returned dict has the same keys as cortical_depth.boundaries, so laplace()
and streamline_depth() run on it unchanged.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.cluster.vq import kmeans2

sys.path.insert(0, str(Path(__file__).parent))
import cortical_depth as cd  # noqa: E402

WM, L1, CTX = 0, 1, 2
DOM = dict(k=12, narrow_um=60, wide_um=150, dens_weight=0.5, smooth_um=40,
           wm_min_area_um2=0.2e6, wm_keep_frac=0.25, l1_min_area_um2=0.03e6,
           island_um2=0.1e6, pia_wm_gap_um=300, pia_keep_frac=0.05,
           mid_ratio=0.8, mid_min_um=40, l1_reach_um=60, low_rel=0.35,
           upper_min=0.5, source=0)
# source: 0 domains, 1 rule WM + domain pia, 2 rules + domain midline, 3 domain WM + rule pia
RULES = cd.boundaries


def tissue_mask(ij, shape, px, p):
    """Same tissue mask as cortical_depth.boundaries."""
    dens = cd.density(ij, shape, p["sigma_um"] / px)
    t = dens > p["tissue_frac"] * np.percentile(dens[dens > 0], 90)
    t = ndimage.binary_fill_holes(ndimage.binary_closing(t, iterations=2))
    return cd.largest(t, min_frac=0.2), dens


def features(cells, subclasses, px, p, d):
    """(raster info, tissue, feature image H x W x F, raw descriptors)."""
    xy = cells[["x", "y"]].to_numpy()
    lo, shape, ij = cd.raster(xy, px, pad=4 * px)
    tissue, dens = tissue_mask(ij, shape, px, p)
    sub = cells["Subclass"].to_numpy()
    ex = (cells["Class"].to_numpy() == cd.EXCIT).astype(float)
    feats, wide = [], None
    for s_um in (d["narrow_um"], d["wide_um"]):
        s = s_um / px
        tot = cd.density(ij, shape, s)
        # one cell's worth of prior, so near-empty pixels are not all one type
        prior = 1.0 / (2 * np.pi * s * s)
        fr = np.stack([cd.density(ij, shape, s, (sub == c).astype(float)) for c in subclasses], -1)
        fr = (fr + prior / len(subclasses)) / (tot + prior)[..., None]
        feats.append(np.sqrt(fr))
        wide = fr
    exd = cd.density(ij, shape, d["wide_um"] / px, ex)
    ref = max(np.percentile(exd[tissue], 90), 1e-9) if tissue.any() else 1.0
    rel = np.clip(exd / ref, 0, 1.5)
    feats.append(d["dens_weight"] * np.sqrt(rel)[..., None])
    up = cd.density(ij, shape, d["wide_um"] / px, (sub == cd.UPPER).astype(float))
    upper = np.divide(up, exd, out=np.zeros_like(up), where=exd > 1e-9)
    return dict(lo=lo, shape=shape, ij=ij, dens=dens, upper=upper), tissue, np.concatenate(feats, -1), wide, rel


def fit(X, k, seed=0, restarts=8):
    """k-means++ with restarts; returns the centres with the lowest inertia."""
    best, out = np.inf, None
    for r in range(restarts):
        c, lab = kmeans2(X, k, iter=60, minit="++", seed=seed + r, missing="warn")
        e = float(((X - c[lab]) ** 2).sum())
        if e < best and len(np.unique(lab)) == k:
            best, out = e, c
    if out is None:
        raise RuntimeError("k-means left empty clusters in every restart")
    return out


def name_domains(mix, rel, subclasses, excit, low_rel=0.35):
    """WM / L1 / cortex per domain, from its mean cell-type mix (K x types) and
    relative excitatory density (K). Few excitatory neurons = not cortex; of
    those, more than 40% oligodendrocytes = WM, the rest = layer 1."""
    ex = mix[:, [subclasses.index(c) for c in subclasses if c in excit]].sum(1)
    ol = mix[:, subclasses.index(cd.OLIGO)]
    low = (rel < low_rel) & (ex < 0.5 * np.median(ex[rel >= low_rel]))
    out = np.full(len(mix), CTX)
    out[low] = L1
    out[low & (ol > 0.4)] = WM
    return out


def drop_small(mask, min_px):
    lab, n = ndimage.label(mask)
    if n == 0:
        return mask
    size = ndimage.sum(mask, lab, range(1, n + 1))
    return np.isin(lab, 1 + np.flatnonzero(size >= min_px))


def midline(space, cortex, px, ratio, min_um, ok=None):
    """Pixels of ``space`` halfway between two banks of ``cortex``: the nearest
    cortex pixels of two neighbours lie far apart compared with how far away
    they are (ratio 1 = on opposite sides). ``ok``: pixels whose nearest
    cortex may count as a bank."""
    if not cortex.any():
        return np.zeros_like(space)
    dist, (fi, fj) = ndimage.distance_transform_edt(~cortex, return_indices=True)
    out = np.zeros_like(space)
    for ax in (0, 1):
        a = [slice(None)] * 2; b = [slice(None)] * 2
        a[ax], b[ax] = slice(None, -1), slice(1, None)
        a, b = tuple(a), tuple(b)
        sep = np.hypot(fi[a] - fi[b], fj[a] - fj[b])
        far = np.minimum(dist[a], dist[b]) * px >= min_um
        if ok is not None:
            far = far & ok[a] & ok[b]
        hit = space[a] & space[b] & far & (sep >= ratio * (dist[a] + dist[b]))
        out[a] |= hit; out[b] |= hit
    return out


def label_image(F, tissue, centres, names, px, d):
    """Pixel classes from the distance to the nearest centre of each class,
    smoothed before the choice so single cells do not break a domain."""
    H, W, _ = F.shape
    dd = np.full((H, W, 3), np.inf)
    ii = np.flatnonzero(tissue.ravel())
    x = F.reshape(H * W, -1)[ii]
    D = ((x[:, None, :] - centres[None]) ** 2).sum(-1)
    norm = ndimage.gaussian_filter(tissue.astype(float), d["smooth_um"] / px)
    for c in (WM, L1, CTX):
        if not (names == c).any():
            continue
        im = np.zeros(H * W); im[ii] = D[:, names == c].min(1)
        im = ndimage.gaussian_filter(im.reshape(H, W), d["smooth_um"] / px)
        dd[..., c] = im / np.maximum(norm, 1e-9)
    lab = dd.argmin(-1)
    lab[~tissue] = -1
    return lab


def boundaries(cells, px, p, model):
    d = model["d"]
    r, tissue, F, _, _ = features(cells, model["subclasses"], px, p, d)
    lab = label_image(F, tissue, model["centres"], model["names"], px, d)
    a = px * px
    src = int(d["source"])
    rule = RULES(cells, px, p) if src else None
    wm = ndimage.binary_opening(lab == WM)
    wm = cd.largest(wm, d["wm_keep_frac"]) if wm.sum() * a >= d["wm_min_area_um2"] else np.zeros_like(wm)
    if wm.any():   # specks of cortex inside white matter
        holes = ndimage.binary_fill_holes(wm) & ~wm
        wm |= holes & ~drop_small(holes, d["island_um2"] / a)
    if src in (1, 2):
        wm = rule["wm"]
    cortex = tissue & ~wm
    # neuron-bearing cortex without the small islands that scattered neurons
    # leave in a sulcus or a frayed layer 1
    core = drop_small((lab == CTX) & cortex, d["island_um2"] / a)
    l1 = drop_small((lab != CTX) & cortex | ((lab == CTX) & cortex & ~core), d["l1_min_area_um2"] / a)
    # a leftover white-matter-like patch next to the real one is not layer 1
    near_wm = ndimage.binary_dilation(wm, iterations=max(1, int(d["pia_wm_gap_um"] / px))) if wm.any() else np.zeros_like(wm)
    t_edge = cd.edge(tissue) & cortex & ~near_wm
    reach = ndimage.distance_transform_edt(~l1) * px if l1.any() else np.full(tissue.shape, np.inf)
    # pia borders the upper layers: at the nearest cortex pixel, L2/3 IT must
    # make up at least upper_min of the excitatory neurons
    if core.any():
        _, (fi, fj) = ndimage.distance_transform_edt(~core, return_indices=True)
        up = r["upper"][fi, fj] >= d["upper_min"]
    else:
        up = np.zeros_like(tissue)
    pia = t_edge & (reach <= d["l1_reach_um"]) & up
    mid = midline(l1 & ~near_wm, core, px, d["mid_ratio"], d["mid_min_um"], up)
    if src in (2, 3):
        pia = rule["pia"] & cortex
    if src != 3:
        pia = pia | mid
    pia = keep_lines(pia, d["pia_keep_frac"])
    return dict(lo=r["lo"], shape=r["shape"], ij=r["ij"], tissue=tissue, wm=wm, cortex=cortex, wm_thr=np.nan,
                pia=pia, wm_b=cortex & ndimage.binary_dilation(wm), px=px, dens_max=r["dens"].max(),
                domains=lab, l1=l1, mid=mid)


def keep_lines(mask, frac):
    """Drop line pieces shorter than ``frac`` of the longest (8-connected)."""
    lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
    if n == 0:
        return mask
    size = ndimage.sum(mask, lab, range(1, n + 1))
    return np.isin(lab, 1 + np.flatnonzero(size >= frac * size.max()))
