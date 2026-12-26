"""Known-answer checks: python test_methods.py"""
import numpy as np
from sklearn.linear_model import Ridge

import run_methods as m
from common import neighbours, score

r = np.random.default_rng(0)
n, reg = 400, np.arange(5)
x = r.normal(size=(n, 40))
truth = np.zeros((5, 40))
for t in range(5, 40):
    truth[t % 5, t] = 1.5
x[:, 5:] += x[:, reg] @ truth[:, 5:]
T = np.broadcast_to(truth, (10, 5, 40))
for name, w in {"corr": m.corr(x, reg), "ridge": m.ridge(x, reg)[0], "forest_tf": m.forest(x, reg, True), "forest_all": m.forest(x, reg, False),
                "boost": np.stack([m.boost_one(x, reg, t) for t in range(40)], 1)}.items():
    s = score(np.broadcast_to(w, T.shape), T, reg)
    print(name, round(s["auprc_ratio"], 2), "ceiling", round(195 / 35, 2)); assert s["auprc_ratio"] > 5.3, name
s = score(np.ones(T.shape), T, reg)["auprc_ratio"]; print("constant weights", round(s, 2)); assert s < 1.6
# closed-form LOO R2 and coefficients against refitting without each cell
xs = x[:30]; W, r2 = m.ridge(xs, reg)
z = (xs - xs.mean(0)) / xs.std(0); t = 7
def loo(a):
    return sum((z[i, t] - Ridge(alpha=a).fit(np.delete(z[:, reg], i, 0), np.delete(z[:, t], i)).predict(z[[i]][:, reg])[0]) ** 2 for i in range(30))
e = [loo(a) for a in m.ALPHAS]; b = int(np.argmin(e))
assert abs((1 - e[b] / 30) - r2[t]) < 0.02, (1 - e[b] / 30, r2[t])
assert np.allclose(Ridge(alpha=m.ALPHAS[b]).fit(z[:, reg], z[:, t]).coef_, W[:, t], atol=1e-6)
nn = neighbours(np.abs(x) * 10, np.arange(50), 20)
assert nn.shape == (50, 20) and all(len(set(q)) == 20 and q[0] == i for i, q in enumerate(nn))
print("all checks pass")
