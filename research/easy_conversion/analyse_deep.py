"""Does a deep search explain the conversion difficulty that eval and material leave open? argv: deep.json"""
import contextlib, io, json, sys, numpy as np
deep = json.load(open(sys.argv[1])); sys.argv = ["x", "good_positions.json", "good_proof.json", "good_games_5k.json"]
with contextlib.redirect_stdout(io.StringIO()): exec(open("analyse_proof.py").read(), globals())
X = np.array([deep[i] for i in k], float); r = np.corrcoef(a, b)[0, 1]; ss = lambda i: ((y[i] - y[i].mean())**2).sum()
rb = [np.corrcoef(a[i], b[i])[0, 1] for i in bs]; c = lambda r: 2 * r / (1 + r)
print("ceiling for R2 of a 2-game mean, from the correlation between games: %.2f [%.2f, %.2f]" % (c(r), *[c(q) for q in np.percentile(rb, [2.5, 97.5])]))
for lin in (False, True):
    e0, e = (y - cv(B, lin))**2, (y - cv(np.c_[B, X], lin))**2; d = [(e0[i].sum() - e[i].sum()) / ss(i) for i in bs]
    print("linear       " if lin else "boosted trees", "R2 baseline %.3f, with 1M-node score %.3f, gain %+.3f [%+.3f, %+.3f]" % (1 - e0.sum() / ss(A), 1 - e.sum() / ss(A), (e0.sum() - e.sum()) / ss(A), *np.percentile(d, [2.5, 97.5])))
print("leader's mean score by 1M-node eval:", "  ".join(f"[{lo},{hi}) {y[(X[:, 0] >= lo) & (X[:, 0] < hi)].mean():.3f} (n={((X[:, 0] >= lo) & (X[:, 0] < hi)).sum()})" for lo, hi in ((-1500, 200), (200, 300), (300, 400), (400, 500), (500, 700), (700, 1501))))
