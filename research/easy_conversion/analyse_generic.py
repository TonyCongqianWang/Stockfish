import json, chess, numpy as np
from collections import defaultdict
rng = np.random.default_rng(0); F = json.load(open("generic_features.json"))
Y = defaultdict(list); H = {x["fen"]: x["res"] for x in json.load(open("endgame_15k.json"))}
for x in json.load(open("endgame_1k_vs_15k.json")): Y[x["fen"]].append(x["res"])
F = [x for x in F if x["fen"] in Y]; y = np.array([np.mean(Y[x["fen"]]) for x in F]); full = np.array([H[x["fen"]] for x in F])
def skel(f):   # type variants of one king+pawn skeleton are not independent
    b = chess.Board(f); return "".join(str(b.piece_at(s) if (q := b.piece_type_at(s)) in (1, 6) else ".") for s in chess.SQUARES)
g = np.unique([skel(x["fen"]) for x in F], return_inverse=True)[1]; G = [np.flatnonzero(g == k) for k in range(g.max() + 1)]
names = ["depth", "eval_err", "volatility", "drift", "bm_changes", "material"]
ev = np.array([x["eval"] for x in F]) / 100; E = np.c_[np.ones(len(F)), ev, ev**2]
z = lambda v: (v - v.mean()) / v.std()
X = np.c_[tuple(z(np.log1p(np.array([x[n] for x in F], float)) if n in ("eval_err", "volatility") else np.array([x[n] for x in F], float)) for n in names)]
T = np.array([[float(x["type"] == t) for t in "QBN"] for x in F]); print(len(F), "positions,", len(G), "skeletons")
print("leader score by type, 1k vs 15k:", {t: round(float(y[[x["type"] == t for x in F]].mean()), 3) for t in "QRBN"}, " all %.3f; both 15k %.3f" % (y.mean(), full.mean()))
fit = lambda A, t, i: np.linalg.lstsq(A[i], t[i], rcond=None)[0]
bsi = [np.concatenate([G[k] for k in rng.integers(0, len(G), len(G))]) for _ in range(1000)]; al = np.arange(len(y))
print("\nEffect of +1 SD at equal eval, one signal at a time [95% CI, clustered]\nsignal        score at 1k vs 15k            loss from time shortage (15k/15k minus 1k/15k)")
for j, n in enumerate(names):
    A = np.c_[E, X[:, j]]; o = f"{n:12s}"
    for t in (y, full - y):
        b = [fit(A, t, i)[-1] for i in bsi]; o += "  %+.3f [%+.3f,%+.3f]     " % (fit(A, t, al)[-1], *np.percentile(b, [2.5, 97.5]))
    print(o)
print("\nOut-of-sample R2 for score at 1k vs 15k (10-fold by skeleton, 20 repeats)")
def cv(A):
    r = []
    for s in range(20):
        fold = np.random.default_rng(s).integers(0, 10, len(G))[g]; p = np.zeros(len(y)); q = np.zeros(len(y))
        for k in range(10):
            tr = np.flatnonzero(fold != k); te = fold == k
            p[te] = A[te] @ fit(A, y, tr); q[te] = y[tr].mean()
        r.append(1 - ((y - p)**2).sum() / ((y - q)**2).sum())
    return np.mean(r)
for n, A in (("eval only", E), ("eval + generic signals", np.c_[E, X]), ("eval + endgame type", np.c_[E, T]), ("eval + both", np.c_[E, X, T])): print(f"  {n:24s} {cv(A):.3f}")
