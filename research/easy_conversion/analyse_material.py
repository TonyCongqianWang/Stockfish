"""Is the material effect just endgame type or pawn count? Score per SD at equal eval, clustered CI."""
import json, os, chess, numpy as np
from collections import defaultdict
rng = np.random.default_rng(0); P = {x["fen"]: x for x in json.load(open("generic_features.json"))}
z = lambda v: (np.array(v, float) - np.mean(v)) / np.std(v)
for ln in (5000, 20000, 80000):
    if not os.path.exists(f"levels_{ln}.json"): continue
    Y = defaultdict(list)
    for x in json.load(open(f"levels_{ln}.json")): Y[x["fen"]].append(x["res"])
    F = list(Y); y = np.array([np.mean(Y[f]) for f in F]); e = np.array([P[f]["eval"] for f in F]) / 100
    sk = ["".join(str(b.piece_at(s)) if b.piece_type_at(s) in (1, 6) else "." for s in chess.SQUARES) for b in map(chess.Board, F)]
    g = np.unique(sk, return_inverse=True)[1]; G = [np.flatnonzero(g == k) for k in range(g.max() + 1)]
    bs = [np.concatenate([G[k] for k in rng.integers(0, len(G), len(G))]) for _ in range(1000)]
    E = np.c_[np.ones(len(F)), e, e**2]; T = np.array([[float(P[f]["type"] == t) for t in "QBN"] for f in F])
    pw = z([len(chess.Board(f).pieces(1, True)) + len(chess.Board(f).pieces(1, False)) for f in F]); mt = z([P[f]["material"] for f in F])
    def rep(n, A, j=-1):
        f = lambda i: np.linalg.lstsq(A[i], y[i], rcond=None)[0][j]
        print(f"   {n:34s} {f(np.arange(len(y))):+.3f} [%+.3f,%+.3f]" % tuple(np.percentile([f(i) for i in bs], [2.5, 97.5])))
    print(f"leader {ln}"); rep("material", np.c_[E, mt]); rep("pawn count, type held fixed", np.c_[E, T, pw]); rep("queen vs rook, pawns held fixed", np.c_[E, pw, T], -3)
    rep("bishop vs rook, pawns held fixed", np.c_[E, pw, T], -2); rep("knight vs rook, pawns held fixed", np.c_[E, pw, T], -1)
