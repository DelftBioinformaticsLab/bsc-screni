"""Known-answer checks: python test_signed_forest.py"""
import time

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor

from signed_forest import signed_forest

r = np.random.default_rng(0)
n, reg = 300, np.arange(6)
x = r.normal(size=(n, 12)); x[:, 6] = 2 * x[:, 0] + r.normal(size=n) * .3; x[:, 7] = -2 * x[:, 1] + r.normal(size=n) * .3; x[:, 8] = x[:, 2] - x[:, 3] + r.normal(size=n) * .3
nn = np.arange(n)[None]
for best, sk in ((1, RandomForestRegressor), (0, ExtraTreesRegressor)):
    S, U = signed_forest(x, nn, reg, 1000, 2, 1, 99, best, 0)
    assert U[0, 0, 6] == U[0, :, 6].max() and S[0, 0, 6] > .5 and U[0, 1, 7] == U[0, :, 7].max() and S[0, 1, 7] < -.5
    assert S[0, 2, 8] > .2 and S[0, 3, 8] < -.2 and np.all(np.abs(S) <= U + 1e-12)
    assert np.all(U[0, reg, reg] == 0)
    for g in (6, 7, 8, 9):
        w = sk(1000, max_features=2, bootstrap=True, random_state=0, n_jobs=-1).fit(x[:, reg], x[:, g]).feature_importances_
        d = np.abs(U[0, :, g] / U[0, :, g].sum() - w).max(); print("largest gap to scikit-learn, gene", g, round(d, 3)); assert d < .02
nn = np.arange(50)[None]; signed_forest(x, nn, reg, 2, 2, 1, 99, 1, 0)
nn = np.stack([np.arange(a, a + 51) for a in range(0, 240, 8)]); ids = 435000 + np.arange(len(nn))
full = signed_forest(x, nn, reg, 100, 3, 5, 99, 1, 7, ids)[0]
assert np.array_equal(full[4:5][:, :, [8, 9]], signed_forest(x, nn[4:5], reg, 100, 3, 5, 99, 1, 7, ids[4:5], [8, 9])[0])  # recomputed alone
assert not np.array_equal(full, signed_forest(x, nn, reg, 100, 3, 5, 99, 1, 8, ids)[0])
print("all checks pass")
