"""Does conversion difficulty persist when both thinking budgets double, and beyond eval/material/deep eval?"""
import contextlib, io, json, sys, numpy as np
sys.argv = ["x", "good_positions.json", "good_proof.json", "good_games_5k.json"]
with contextlib.redirect_stdout(io.StringIO()): exec(open("analyse_proof.py").read(), globals())
T = json.load(open("good_games_10k.json")); D2 = json.load(open("good_deep.json"))
z = np.array([T[i][0][0] for i in k], float); X = np.c_[B, np.array([D2[i] for i in k], float)]
print("sample game records:", Y[k[0]], T[k[0]])
def resid(t):
    global y
    old, y = y, t; r = t - cv(X, True); y = old; return r
ra, rb, rz = resid(a.astype(float)), resid(b.astype(float)), resid(z)
def show(n, p, q):
    c = lambda i: np.corrcoef(p[i], q[i])[0, 1]
    print("%-46s %.3f [%.3f, %.3f]" % (n, c(A), *np.percentile([c(i) for i in bs], [2.5, 97.5])))
print("mean score 5k/60k %.3f, 10k/120k %.3f" % (y.mean(), z.mean()))
show("raw: two games, same budget", a, b); show("raw: mean of 5k games vs 10k game", (a + b) / 2, z); show("raw: single 5k game vs 10k game", a, z); show("raw: other single 5k game vs 10k game", b, z)
show("after eval+material+1M eval: same budget", ra, rb); show("after eval+material+1M eval: a vs 10k", ra, rz); show("after eval+material+1M eval: b vs 10k", rb, rz)
