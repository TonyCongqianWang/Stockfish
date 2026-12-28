"""Can stale TT moves be recognised before searching them? Linear score usable in the engine. argv: logdir"""
import glob, sys, numpy as np
from sklearn.linear_model import LogisticRegression as LR
from sklearn.metrics import roc_auc_score
src = open("analyse_refute.py").read(); exec(src[src.index("dt = np.dtype"):src.index("KEYS")])
D, g = [], []
for i, f in enumerate(sorted(glob.glob(sys.argv[1] + "/*.bin"))):
    d = np.fromfile(f, dt)[:30000]; d = d[(d["depth"] >= 5) & ~((d["flags"] >> 4) & 1).astype(bool)]; D.append(d); g.append(np.full(len(d), i))
d, g = np.concatenate(D), np.concatenate(g); y = d["loss"] > 0; b = lambda k: ((d["flags"] >> k) & 1).astype(float)
N = ["margin/100 (cap 4)", "in check", "depth gap (cap 6)", "depth (cap 15)", "cut node", "capture", "history/10000"]
X = np.c_[np.minimum(d["margin"], 400)/100, b(3), np.minimum(d["depth"] - d["ttDepth"], 6), np.minimum(d["depth"], 15), b(5), b(1), d["hist"]/10000].astype(float)
f = g % 2; p = np.zeros(len(y))
for k in (0, 1): p[f == k] = LR(max_iter=500).fit(X[f != k], y[f != k]).predict_proba(X[f == k])[:, 1]
m = LR(max_iter=500).fit(X, y); w = 2.0 ** np.minimum(d["depth"] * .55, 12)     # rough subtree size
print(f"{len(y)} re-searched TT moves at depth >= 5, not ttPv; refuted {100*y.mean():.1f}%; AUC {roc_auc_score(y, p):.3f} (margin only {roc_auc_score(y, -d['margin'].astype(float)):.3f})")
print("intercept %.3f" % m.intercept_[0], {k: round(float(c), 3) for k, c in zip(N, m.coef_[0])})
for t in (.15, .2, .25, .3, .4, .5):
    s = p > t; print(f"  predicted > {t:.2f}: {100*s.mean():5.1f}% of moves, really refuted {100*y[s].mean():.0f}%, holds {100*(s & y).sum()/y.sum():.0f}% of all refutations ({100*w[s & y].sum()/w[y].sum():.0f}% weighted by size)")
