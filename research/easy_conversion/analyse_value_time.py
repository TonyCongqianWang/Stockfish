import json, sys, numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor as H
d = json.load(open(sys.argv[1])); y = np.array([x["gain"] for x in d]); g = np.array([x["game"] for x in d]); rng = np.random.default_rng(0)
for x in d: x["abs"] = abs(x["score"]); x["exp"] = x["win"] + x["draw"] / 2; x["open"] = x["win"] * (1 - x["win"]) + x["loss"] * (1 - x["loss"])
ug = np.unique(g); I = [np.flatnonzero(g == k) for k in ug]; bs = [np.concatenate([I[k] for k in rng.integers(0, len(I), len(I))]) for _ in range(500)]
print(f"{len(y)} positions, {len(ug)} games; mean gain of 4x time {y.mean():.4f} +- {y.std()/len(y)**.5:.4f}")
S = {"time manager's signals": ["changes", "since_change", "drop_prev", "drop_in"], "score level": ["score", "open", "draw"], "phase": ["material", "ply", "legal"]}
S["time manager + level"] = S["time manager's signals"] + S["score level"]; S["time manager + phase"] = S["time manager's signals"] + S["phase"]
S["everything"] = S["time manager + level"] + S["phase"] + ["vol", "bm_capture", "check", "depth", "r50"]
def cv(c):
    X = np.array([[float(x[k]) for k in c] for x in d]); p = np.zeros(len(y))
    for r in range(3):
        f = np.random.default_rng(r).integers(0, 5, len(ug))[np.searchsorted(ug, g)]
        for k in range(5): p[f == k] += H(max_iter=80, learning_rate=.04, max_leaf_nodes=6, min_samples_leaf=200, l2_regularization=10).fit(X[f != k], y[f != k]).predict(X[f == k])
    return p
P = {n: cv(c) for n, c in S.items()}
def share(p, i, q=1/3): j = i[np.argsort(-p[i], kind="stable")]; return y[j[:int(len(j) * q)]].sum() / y[i].sum()
print("\nshare of all the available gain found in the third of positions each model picks (random = 33%)")
al = np.arange(len(y))
for n, p in P.items(): print(f"  {n:26s} {100*share(p, al):3.0f}%%  [%.0f, %.0f]" % tuple(100 * np.percentile([share(p, i) for i in bs], [2.5, 97.5])))
for a in ("time manager + level", "time manager + phase", "everything"): print(f"  {a} minus time manager: %+.0f points [%+.0f, %+.0f]" % (100*(share(P[a], al) - share(P["time manager's signals"], al)), *(100*np.percentile([share(P[a], i) - share(P["time manager's signals"], i) for i in bs], [2.5, 97.5]))))
print("\ngain per move x1000 by signal (quintiles, low to high)")
for k in ("abs", "score", "open", "material", "ply", "legal", "changes", "since_change", "drop_prev", "drop_in", "vol", "bm_capture", "check", "r50"):
    v = np.array([float(x[k]) for x in d]); e = np.unique(np.quantile(v, [0, .2, .4, .6, .8, 1])); b = np.clip(np.searchsorted(e, v, "right") - 1, 0, max(len(e) - 2, 0))
    if len(np.unique(v)) <= 2: b = (v > 0).astype(int)
    print(f"  {k:13s} " + "  ".join(f"[{v[b==j].min():.4g}..{v[b==j].max():.4g}] {1000*y[b==j].mean():.1f}±{1000*y[b==j].std()/(b==j).sum()**.5:.1f}" for j in np.unique(b)))
