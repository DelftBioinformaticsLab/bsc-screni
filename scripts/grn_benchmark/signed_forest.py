"""Signed forests, compiled and parallel over cells.

Every split credits its regulator with the drop in squared error, as a normal forest does, and with a sign:
plus if the target is higher on the high side of the split, minus if it is lower. Weights are the summed
credits over all trees as a share of the target's variance, so they are not forced to add up to 1."""
import numpy as np
from numba import njit, prange


@njit(cache=True, fastmath=True)
def _forest(X, y, skip, trees, mtry, min_leaf, max_depth, best_split, seed, out, unsigned):
    """X: regulators x cells. Adds signed and unsigned credit per regulator."""
    np.random.seed(seed)
    p, n = X.shape
    tot = ((y - y.mean()) ** 2).sum()
    if tot <= 1e-12:
        return
    idx, feat = np.empty(n, np.int64), np.arange(p)
    st = np.empty((2 * n + 2, 3), np.int64)
    v, w = np.empty(n), np.empty(n)
    for _ in range(trees):
        for i in range(n):
            idx[i] = np.random.randint(n)
        top = 1
        st[0] = (0, n, 0)
        while top:
            top -= 1
            a, b, dep = st[top]
            m = b - a
            if m < 2 * min_leaf or m < 2 or dep >= max_depth:
                continue
            sy = 0.0
            for i in range(a, b):
                sy += y[idx[i]]
            bg, bf, bt, bs, seen, j = 1e-12, -1, 0.0, 0.0, 0, 0
            while seen < mtry and j < p:
                q = np.random.randint(j, p)
                f = feat[q]; feat[q] = feat[j]; feat[j] = f
                j += 1
                if f == skip:
                    continue
                lo = hi = X[f, idx[a]]
                for i in range(a + 1, b):
                    u = X[f, idx[i]]
                    if u < lo:
                        lo = u
                    elif u > hi:
                        hi = u
                if hi <= lo:
                    continue                      # constant here: does not count as a try, as in scikit-learn
                seen += 1
                if best_split:                    # normal forest: try every threshold
                    for i in range(m):
                        u, z = X[f, idx[a + i]], y[idx[a + i]]
                        r = i - 1
                        while r >= 0 and v[r] > u:
                            v[r + 1] = v[r]; w[r + 1] = w[r]; r -= 1
                        v[r + 1] = u; w[r + 1] = z
                    sl = 0.0
                    for i in range(m - 1):
                        sl += w[i]
                        nl = i + 1
                        if v[i + 1] <= v[i] or nl < min_leaf or m - nl < min_leaf:
                            continue
                        d = (sy - sl) / (m - nl) - sl / nl
                        g = d * d * nl * (m - nl) / m
                        if g > bg:
                            bg, bf, bt, bs = g, f, 0.5 * (v[i] + v[i + 1]), d
                else:                             # extra-trees: one random threshold
                    t = lo + (hi - lo) * np.random.random()
                    sl, nl = 0.0, 0
                    for i in range(a, b):
                        if X[f, idx[i]] <= t:
                            sl += y[idx[i]]; nl += 1
                    if nl < min_leaf or m - nl < min_leaf:
                        continue
                    d = (sy - sl) / (m - nl) - sl / nl
                    g = d * d * nl * (m - nl) / m
                    if g > bg:
                        bg, bf, bt, bs = g, f, t, d
            if bf < 0:
                continue
            c = bg / tot / trees
            unsigned[bf] += c
            out[bf] += c if bs > 0 else -c
            i, e = a, b - 1
            while i <= e:
                if X[bf, idx[i]] <= bt:
                    i += 1
                else:
                    r = idx[i]; idx[i] = idx[e]; idx[e] = r; e -= 1
            if i == a or i == b:
                continue
            st[top] = (a, i, dep + 1); st[top + 1] = (i, b, dep + 1)
            top += 2


@njit(cache=True, parallel=True)
def _run(x, nn, reg, trees, mtry, min_leaf, max_depth, best_split, seed, ids, genes):
    C, R, G = len(nn), len(reg), len(genes)
    S, U = np.zeros((C, R, G)), np.zeros((C, R, G))
    for c in prange(C):
        k = nn.shape[1]
        X, y = np.empty((R, k)), np.empty(k)
        for r in range(R):
            for i in range(k):
                X[r, i] = x[nn[c, i], reg[r]]
        for j in range(G):
            g = genes[j]
            skip = -1
            for r in range(R):
                if reg[r] == g:
                    skip = r
            for i in range(k):
                y[i] = x[nn[c, i], g]
            s, u = np.zeros(R), np.zeros(R)
            _forest(X, y, skip, trees, mtry, min_leaf, max_depth, best_split, (seed + ids[c] * x.shape[1] + g) % 2**32, s, u)
            S[c, :, j] = s; U[c, :, j] = u
    return S, U


def signed_forest(x, nn, reg, trees, mtry, min_leaf, max_depth, best_split, seed, ids=None, genes=None):
    """x: cells x genes; nn: per scored cell its neighbourhood. Returns signed and unsigned weights, cells x regulators x genes.
    ids: a fixed number per scored cell. With the same seed and ids, any cell or gene can be recomputed on its own, exactly."""
    ids = np.arange(len(nn)) if ids is None else np.asarray(ids, np.int64)
    genes = np.arange(x.shape[1]) if genes is None else np.asarray(genes, np.int64)
    return _run(x, nn, reg, trees, mtry, min_leaf, max_depth, best_split, seed, ids, genes)
