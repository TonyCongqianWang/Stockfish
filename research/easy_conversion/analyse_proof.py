"""Test 2: does proof cost (or ordering surprise) predict conversion beyond eval and material? argv: positions proof games"""
import json, sys, numpy as np
from sklearn.ensemble import GradientBoostingRegressor as G
from sklearn.linear_model import RidgeCV
P, D, Y = (json.load(open(a)) for a in sys.argv[1:4]); k = [i for i, d in enumerate(D) if d]; d = [D[i] for i in k]
s = np.array([abs(P[i][1]) for i in k], float); y = np.array([np.mean([g[0] for g in Y[i]]) for i in k]); rng = np.random.default_rng(0)
f = lambda *c: np.array([[x[j] for j in c] for x in d], float); B = np.c_[f("normal", "material", "pawns"), s]
a, b = np.array([[g[0] for g in Y[i]] for i in k]).T; print(len(y), "positions, 2 games each; mean leader score %.3f; correlation between the two games %.2f" % (y.mean(), np.corrcoef(a, b)[0, 1]))
def cv(X, lin):
    p = np.zeros(len(y))
    for r in range(4):
        fo = np.random.default_rng(r).integers(0, 5, len(y))
        for j in range(5):
            m = RidgeCV(np.logspace(-2, 4, 7)) if lin else G(n_estimators=80, max_depth=3, learning_rate=.05, subsample=.7, min_samples_leaf=40, random_state=r)
            mu, sd = X[fo != j].mean(0), X[fo != j].std(0) + 1e-9; Z = lambda q: np.c_[(q - mu) / sd, ((q - mu) / sd)**2] if lin else q
            p[fo == j] += m.fit(Z(X[fo != j]), y[fo != j]).predict(Z(X[fo == j]))
    return p / 4
R = lambda e, i: 1 - e[i].sum() / ((y[i] - y[i].mean())**2).sum(); A = np.arange(len(y)); bs = [rng.integers(0, len(y), len(y)) for _ in range(1000)]
F = {"shuffled proof350 (control)": f("proof350", "ok350")[rng.permutation(len(y))], "proof +2.5": f("proof250"), "proof +3.5": f("proof350", "ok350"), "both proofs": f("proof250", "proof350", "ok350"),
     "ordering waste, rank": f("nwaste", "nrank"), "all": f("proof250", "proof350", "ok350", "nwaste", "nrank", "ndepth")}
for lin in (False, True):
    e0 = (y - cv(B, lin))**2; print(("linear" if lin else "boosted trees") + ": out-of-sample R2 with eval+material+pawns %.4f" % R(e0, A))
    for n, X in F.items(): e = (y - cv(np.hstack([B, X]), lin))**2; print("  + %-28s %+.4f [%+.4f, %+.4f]" % (n, R(e, A) - R(e0, A), *np.percentile([R(e, i) - R(e0, i) for i in bs], [2.5, 97.5])))
res = y - cv(B, False); print("leader's score minus prediction, by proof cost of +3.5 (cheap to expensive; last = not proved)"); ok = f("ok350")[:, 0] > 0; c = f("proof350")[:, 0]; q = np.searchsorted(np.quantile(c[ok], [1/3, 2/3]), c, "right"); q[~ok] = 3
for j in range(4): print("  n=%4d raw score %.3f  residual %+.3f ± %.3f" % ((q == j).sum(), y[q == j].mean(), res[q == j].mean(), res[q == j].std() / (q == j).sum()**.5))
