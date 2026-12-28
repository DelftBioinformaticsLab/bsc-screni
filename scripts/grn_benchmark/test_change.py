"""Known-answer checks for the change test. python test_change.py"""
import numpy as np
from sklearn.linear_model import Lasso, Ridge

from change import G, P, _cd, corr, lasso_all, lognorm, neighbours, ridge, score, shuffle
from simulate_change import simulate

o = simulate(.25, 60, 0); D, d = o["donor"], o["depth"]; W = o["W"]; n = len(D)
assert (o["kind"] == 1).sum() == 30 == (o["kind"] == 2).sum() and abs((W < 0).sum() / (W != 0).sum() - .25) < .04 and ((W != 0).sum(0) == 4).all()
T = np.repeat(W[None], n, 0)  # true links per cell, plus a little noise
g = np.random.default_rng(1)
for i, t in np.argwhere(o["kind"] == 1): T[:, i, t] *= (2 * d, 2 - 2 * d, 2 - 4 * d)[o["how"][i, t]]
for i, t in np.argwhere(o["kind"] == 2): T[:, i, t] *= np.where(o["ad"][D], (-.5, .25, .75)[o["how"][i, t]], (1, 1, 0)[o["how"][i, t]])
r = score(T + g.normal(0, .2, T.shape), o); print({a: round(float(b), 3) for a, b in r.items()})
assert r["hit"] == 1 and r["plus_right"] == 1 == r["minus_right"] and .03 < r["depth_false"] < .07 and .03 < r["ad_false"] < .07 and r["ad_called_right"] > .8
z = lognorm(o); nn = neighbours(z, D, 30); assert nn.shape == (n, 31) and (D[nn] == D[:, None]).all() and (nn[:, 0] == np.arange(n)).all() and all(len(set(a)) == 31 for a in nn)
s = shuffle(z, D, d); assert np.array_equal(s[:, P:], z[:, P:]) and all(np.allclose(np.sort(s[D == q, 3]), np.sort(z[D == q, 3])) for q in range(3)) and not np.allclose(s[:, :P], z[:, :P])
x = z[nn[5]][:, :P + G]; x = x - x.mean(0); x = np.divide(x, x.std(0), out=np.zeros_like(x), where=x.std(0) > 1e-9); X, y = x[:, :P], x[:, P + 7]; b = np.zeros(P); _cd(X.T @ X / 31, X.T @ y / 31, b, .15, 1e-8, 5000)
assert np.abs(b - Lasso(.15, fit_intercept=False, tol=1e-10, max_iter=100000).fit(X, y).coef_).max() < 1e-4
B = ridge(z[nn[5]][:, :P + G]); assert min(np.abs(B[:, 7] - Ridge(a, fit_intercept=False).fit(X, y).coef_).max() for a in np.logspace(-1, 4, 11)) < 1e-6
assert abs(corr(z[nn[5]])[4, 7] - np.corrcoef(z[nn[5]][:, 4], z[nn[5]][:, P + 7])[0, 1]) < 1e-9
L = lasso_all(np.ascontiguousarray(z[:, :P + G]), nn[:40]); print("links kept by lasso per gene", (L != 0).sum(1).mean().round(1)); assert np.isfinite(L).all() and 0 < (L != 0).mean() < .5
print("all checks pass")
