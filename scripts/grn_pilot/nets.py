"""Shared steps: normalise, find neighbours, and the ridge network of one nucleus. Settings decided on 30 December 2026."""
import numpy as np
import scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors

SEED, K, CUT, HVG, PCS, SAMPLE_MIN = 20051006, 100, .05, 3000, 20, 120


def lognorm(x, total): return (sp.diags(total / np.maximum(np.asarray(x.sum(1)).ravel(), 1)) @ x).tocsr().log1p().tocsr()


def scores(l, f):
    """The 20 components for the nuclei of one donor, centred on that donor."""
    z = l[:, f["hvg"]].toarray(); z -= z.mean(0); return (np.clip(z / f["sd"], -10, 10) - f["pca_mean"]) @ f["pca"].T


def near(p, k=K):
    """Each nucleus itself, then its k most similar nuclei from the same donor."""
    i = NearestNeighbors(n_neighbors=k + 1).fit(p).kneighbors(p, return_distance=False); return np.array([np.r_[a, r[r != a][:k]] for a, r in enumerate(i)], np.int32)


def std(x):
    x = x - x.mean(0); s = x.std(0); return np.divide(x, s, out=np.zeros_like(x), where=s > 1e-6)


def ridge(x, tf, a):
    """x: neighbourhood x genes (log). Weights TFs x genes. A TF never predicts itself: that column is refitted without it, in closed form."""
    Y = std(x.astype("f8")); X = Y[:, tf]; S = np.linalg.solve(X @ X.T + a * np.eye(len(X)), Y); W = X.T @ S; h = np.einsum("ij,ij->j", X, S[:, tf])
    W[:, tf] /= 1 - h; W[np.arange(len(tf)), tf] = 0; return W


def ridge_all(x, tf, a):
    """The same for one network from all nuclei of a donor at once (many nuclei): solved on the TF side."""
    Y = std(x.astype("f8")); X = Y[:, tf]; B = np.linalg.inv(X.T @ X + a * np.eye(len(tf))); W = B @ (X.T @ Y); W[:, tf] = -B / np.diag(B); W[np.arange(len(tf)), tf] = 0; return W
