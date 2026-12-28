import json, sys, numpy as np
from sklearn.ensemble import GradientBoostingRegressor as G
d = json.load(open(sys.argv[1])); y = np.array([x["y"] for x in d]); f = lambda *k: np.array([[x[j] for j in k] for x in d], float); rng = np.random.default_rng(0)
B = ("normal", "material", "pawns"); K = [k for k in ("h3", "h2", "h1", "h2d") if k in d[0]]
def cv(X):
    p = np.zeros(len(y))
    for r in range(4):
        fo = np.random.default_rng(r).integers(0, 5, len(y))
        for k in range(5): p[fo == k] += G(n_estimators=80, max_depth=3, learning_rate=.05, subsample=.7, min_samples_leaf=40, random_state=r).fit(X[fo != k], y[fo != k]).predict(X[fo == k])
    return p / 4
b = cv(f(*B)); e0 = (y - b)**2; R = lambda e, i: 1 - e[i].sum() / ((y[i] - y[i].mean())**2).sum(); A = np.arange(len(y)); bs = [rng.integers(0, len(y), len(y)) for _ in range(1000)]
print(len(y), "positions; mean leader score %.3f; out-of-sample R2 with eval+material: %.4f" % (y.mean(), R(e0, A)))
sh = f("h2")[rng.permutation(len(y))]
for n, X in [("shuffled h2 (control)", sh)] + [(k, f(k)) for k in K] + [("all", f(*K))]:
    e = (y - cv(np.hstack([f(*B), X])))**2; print("  + %-22s R2 %+.4f [%+.4f, %+.4f]" % (n, R(e, A) - R(e0, A), *np.percentile([R(e, i) - R(e0, i) for i in bs], [2.5, 97.5])))
print("score lost by the handicap (normal - h), and leader's score residual by tercile of it (low to high):")
for k in K:
    g = f("normal")[:, 0] - f(k)[:, 0]; q = np.searchsorted(np.quantile(g, [1/3, 2/3]), g, "right"); res = y - b
    print("  %-4s median %4.0f cp  " % (k, np.median(g)), "  ".join("%+.3f±%.3f" % (res[q == j].mean(), res[q == j].std() / (q == j).sum()**.5) for j in np.unique(q)))
