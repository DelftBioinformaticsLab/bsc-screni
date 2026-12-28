"""Simulated subtype in which some links change with depth or in AD donors. python simulate_change.py OUT.npz REPRESSION CELLS_PER_DONOR SEED [SHAPE]
24 donors (12 AD), 100 TFs in 20 groups that rise together to different degrees, 300 target genes with 4 TFs each, 1,000 other genes.
30 genes have one link that grows, fades or flips with depth; 30 others have one that flips, disappears or appears in AD donors.
Everything else (levels, donor shifts, data quality, also worse in AD) differs too, but those links stay the same.
SHAPE is how a gene responds to a TF: line (default), bend (levels off or switches), hump (rises, then falls), mix (a third of each),
real (35% line, 60% bend, 5% hump). Add +group, as in real+group, to change all links of 5 TFs with depth and of 5 other TFs in AD, instead of single links.
More parts, to make it harder as real data is (sizes are our assumptions): act (TF RNA is only a rough measure of TF activity), hidden (3 unmeasured
causes push TFs and genes), mix (an unnoticed cell state that is more common in AD), pos (depth is known with an error), weak (TFs explain 20% of a gene, not 40%),
full (all five), none (nothing changes, to count invented changes)."""
import os
import sys

import numpy as np


def respond(x, shape, g):
    """The TF level as the gene feels it, with the same mean and spread as x, so only the shape differs."""
    if shape == "mix":
        shape = ("line", "bend", "hump")[g.integers(3)]
    if shape == "real":
        shape = g.choice(["line", "bend", "hump"], p=[.35, .6, .05])
    if shape == "line":
        return x
    u = (x - x.mean()) / x.std(); c = g.normal(0, .5); f = 1 / (1 + np.exp(-g.choice([2, 10]) * (u - c))) if shape == "bend" else -(u - c)**2
    return (f - f.mean()) / f.std() * x.std() + x.mean()


def simulate(rep, n, seed, D=24, P=100, G=300, B=1000, shape="line"):
    g = np.random.default_rng(seed); N = D * n
    donor = np.repeat(np.arange(D), n); ad = np.arange(D) % 2 == 1; d = g.random(N); w = P // 20; grp = np.arange(P) // w; a = ad[donor]
    R = g.permutation(np.repeat([0, .3, .6, .9], 5)); F = g.normal(size=(N, 20)); s = .6
    lev = lambda m, dep, don, dis: (d[:, None] - .5) * g.normal(0, dep, m) + g.normal(0, don, (D, m))[donor] + a[:, None] * g.normal(0, dis, m)
    X = s * (np.sqrt(R[grp]) * F[:, grp] + np.sqrt(1 - R[grp]) * g.normal(size=(N, P))) + lev(P, .3, .2, .1)
    W = np.zeros((P, G)); kind = np.zeros((P, G), int); how = np.zeros((P, G), int); strength = g.uniform(.5, 1, D) * ad
    for t in range(G):
        W[[g.choice(np.flatnonzero(grp == h)) for h in g.choice(20, 4, False)], t] = np.where(g.random(4) < rep, -.5, .5)
    shape, *more = shape.split("+"); h = np.random.default_rng([seed, 1]); e = np.random.default_rng([seed, 2]); extra = np.zeros((N, G + B))
    if "full" in more:
        more += ["act", "hidden", "mix", "pos", "weak"]
    if "hidden" in more:
        H = e.normal(size=(N, 3)); on = lambda m: H @ (e.normal(0, .3, (3, m)) * (e.random(m) < .5)); X = X + on(P); extra += on(G + B)
    if "mix" in more:
        b = e.random(N) < np.clip(.3 + .3 * a + e.normal(0, .1, D)[donor], 0, 1); on = lambda m: b[:, None] * e.normal(0, .5, m) * (e.random(m) < .4); X = X + on(P); extra += on(G + B)
    Y = np.zeros((N, G)); ch = g.permutation(G)[:60]
    if "none" in more:
        ch = []
    if "group" in more:
        ch = []
        for q, i in enumerate(h.permutation(20)[:10] * w + h.integers(w, size=10)):
            on = W[i] != 0; kind[i, on] = 1 + q // 5; how[i, on] = h.integers(3) if q < 5 else (0, 0, 1, 2)[h.integers(4)]
    for q, t in enumerate(ch):
        i = g.choice(np.flatnonzero(W[:, t])); kind[i, t] = 1 if q < 30 else 2; how[i, t] = g.integers(3) if q < 30 else (0, 0, 1, 2)[g.integers(4)]
    for t in range(G):
        for i in np.flatnonzero(W[:, t]):
            z = strength[donor]; m = np.ones(N)
            if kind[i, t] == 1: m = (2 * d, 2 - 2 * d, 2 - 4 * d)[how[i, t]]
            if kind[i, t] == 2: m = (1 - 2 * z, 1 - z, z)[how[i, t]]
            Y[:, t] += W[i, t] * m * respond(X[:, i], shape, h)
    Y = .65 * (Y + s * np.sqrt(4 if "weak" in more else 1.5) * g.normal(size=(N, G))) + lev(G, .3, .2, .1)
    O = .3 * F[:, g.integers(20, size=B)] * (g.random(B) < .5) + .4 * g.normal(size=(N, B)) + lev(B, .4, .2, .1)
    if "act" in more:
        X = X + s * e.normal(size=X.shape)
    Z = np.c_[X, np.c_[Y, O] + extra]; lib = np.exp(g.normal(0, .4, N) + g.normal(0, .25, D)[donor] + np.log(.8) * a)
    mean = np.exp(np.r_[g.normal(np.log(.5), 1, P), g.normal(np.log(1.5), .8, G), g.normal(0, 1, B)])
    return dict(clean=Z.astype("f4"), counts=g.poisson(lib[:, None] * mean * np.exp(Z)).astype("i4"), lib=lib, donor=donor, ad=ad, depth=np.clip(d + e.normal(0, .13, N), 0, 1) if "pos" in more else d, W=W, kind=kind, how=how, grp=grp, R=R)


if __name__ == "__main__":
    o = simulate(float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), shape=sys.argv[5] if len(sys.argv) > 5 else "line", P=int(os.environ.get("TFS", 100))); np.savez(sys.argv[1], **o)
    c = o["counts"]; print(c.shape, "median genes per cell", np.median((c > 0).sum(1)), "zeros TFs", (c[:, :o["W"].shape[0]] == 0).mean().round(2), "targets", (c[:, len(o["W"]):len(o["W"]) + 300] == 0).mean().round(2))
