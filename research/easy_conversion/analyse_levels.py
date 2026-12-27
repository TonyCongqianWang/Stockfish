import json, os, chess, numpy as np
from collections import defaultdict
rng = np.random.default_rng(0); R = {x["fen"]: x for x in json.load(open("regret.json"))}; Gf = {x["fen"]: x for x in json.load(open("generic_features.json"))}
def skel(f):
    b = chess.Board(f); return "".join(str(b.piece_at(s)) if b.piece_type_at(s) in (1, 6) else "." for s in chess.SQUARES)
z = lambda v: (np.array(v, float) - np.mean(v)) / (np.std(v) or 1)
fit = lambda A, y, i: np.linalg.lstsq(A[i], y[i], rcond=None)[0]
for ln in (5000, 20000, 80000):
    fn = f"levels_{ln}.json"
    if not os.path.exists(fn): continue
    Y = defaultdict(list); ev = {}
    for x in json.load(open(fn)): Y[x["fen"]].append(x["res"]); ev[x["fen"]] = x["eval"] / 100
    F = [f for f in Y if f in R and f in Gf]; M = np.array([Y[f] for f in F]); y = M.mean(1); n = M.shape[1]; e = np.array([ev[f] for f in F])
    ceil = max(0, 1 - M.var(1, ddof=1).mean() / n / y.var(ddof=1))
    g = np.unique([skel(f) for f in F], return_inverse=True)[1]; G = [np.flatnonzero(g == k) for k in range(g.max() + 1)]
    print(f"\n== leader {ln} vs defender {3*ln}: {len(F)} positions x {n} games  W/D/L {100*(M==1).mean():.0f}/{100*(M==.5).mean():.0f}/{100*(M==0).mean():.0f}%  score {y.mean():.3f}  max R2 {ceil:.2f}")
    E = np.c_[np.ones(len(F)), e, e**2]; b = min(ln, 20000)
    S = {f"decision loss, WDL ({b})": z([R[f][f"wdl_{b}"] for f in F]), f"decision loss, log cp ({b})": z(np.log1p([max(0, R[f][f"cp_{b}"]) for f in F]))}
    for k in ("depth", "eval_err", "volatility", "drift", "bm_changes", "material"):
        v = np.array([Gf[f][k] for f in F], float); S[k] = z(np.log1p(v) if k in ("eval_err", "volatility") else v)
    bs = [np.concatenate([G[k] for k in rng.integers(0, len(G), len(G))]) for _ in range(1000)]
    for k, v in S.items():
        A = np.c_[E, v]; print(f"   {k:30s} per SD {fit(A, y, np.arange(len(y)))[-1]:+.3f} [%+.3f,%+.3f]" % tuple(np.percentile([fit(A, y, i)[-1] for i in bs], [2.5, 97.5])))
    def cv(A):
        r = []
        for s in range(20):
            fo = np.random.default_rng(s).integers(0, 10, len(G))[g]; p = np.zeros(len(y)); q = p.copy()
            for k in range(10):
                tr = np.flatnonzero(fo != k); te = fo == k; p[te] = A[te] @ fit(A, y, tr); q[te] = y[tr].mean()
            r.append(1 - ((y - p)**2).sum() / ((y - q)**2).sum())
        return np.mean(r)
    K = list(S.values()); print("   out-of-sample R2: eval %.3f | +decision loss %.3f | +generic %.3f | +all %.3f" % (cv(E), cv(np.c_[E, np.c_[tuple(K[:2])]]), cv(np.c_[E, np.c_[tuple(K[2:])]]), cv(np.c_[E, np.c_[tuple(K)]])))
