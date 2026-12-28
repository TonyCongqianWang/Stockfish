"""What makes a shallower TT lower bound trustworthy? Events eligible for the small ProbCut except for its margin."""
import glob, sys, numpy as np
from sklearn.linear_model import LogisticRegression as LR
from sklearn.metrics import roc_auc_score
src = open("analyse_refute.py").read(); exec(src[src.index("dt = np.dtype"):src.index("KEYS")])
D = []; g = []
for i, f in enumerate(sorted(glob.glob(sys.argv[1] + "/*.bin"))):
    d = np.fromfile(f, dt)[:30000]; d = d[(d["ttDepth"] >= d["depth"] - 4) & (d["margin"] < 404)]; D.append(d); g.append(np.full(len(d), i))
d, g = np.concatenate(D), np.concatenate(g); y = d["loss"] > 0; fl = d["flags"]; b = lambda k: ((fl >> k) & 1).astype(float); noc = b(3) == 0
S = {"margin/100": d["margin"]/100, "(eval-beta)/100": np.clip(d["seval"], -600, 600)/100, "in check": b(3), "depth gap": (d["depth"]-d["ttDepth"]).astype(float), "depth": np.minimum(d["depth"], 15).astype(float),
     "cut node": b(5), "ttPv": b(4), "capture": b(1), "history/10000": d["hist"]/10000, "|corr|/1000": np.abs(d["corr"])/1000.}
X = np.c_[tuple(S.values())]; f = g % 2; print(len(y), "events, refuted %.1f%%" % (100*y.mean()))
m = LR(max_iter=500).fit(X, y); print("logistic coefficients:", {k: round(float(c), 3) for k, c in zip(S, m.coef_[0])})
def cvp(c):
    p = np.zeros(len(y)); A = X[:, c]
    for k in (0, 1): p[f == k] = LR(max_iter=500).fit(A[f != k], y[f != k]).predict_proba(A[f == k])[:, 1]
    return p
top = lambda p, x: 100*y[np.argsort(p)[:int(len(y)*x)]].mean()
print("AUC / refuted% among safest 10/25/50%"); n = list(S)
for c in ([0], [0, 1, 2], [0, 5], [0, 4, 3], [0, 1, 2, 5], [0, 1, 2, 3, 4, 5], list(range(10))):
    p = cvp(c); print(f"  {roc_auc_score(y, p):.3f}  {top(p,.1):5.2f} {top(p,.25):5.2f} {top(p,.5):5.2f}   {' + '.join(n[i] for i in c)}")
print("refuted% by static eval minus beta (rows) x margin (cols 0-50 50-150 150-404); share of events")
for lo, hi in ((-2001,-200),(-200,-50),(-50,50),(50,200),(200,2001)):
    r = noc & (d["seval"] >= lo) & (d["seval"] < hi); print(f"  {lo:6d}..{hi:5d}: " + "  ".join(f"{100*y[r&(d['margin']>=a)&(d['margin']<c)].mean():5.1f}% ({100*(r&(d['margin']>=a)&(d['margin']<c)).mean():4.1f}%)" for a, c in ((0,50),(50,150),(150,404))))
print("by cut node: no %.1f%% (%.0f%% of events), yes %.1f%%" % (100*y[b(5)==0].mean(), 100*(b(5)==0).mean(), 100*y[b(5)==1].mean()))
