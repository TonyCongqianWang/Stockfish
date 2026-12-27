import json, chess, numpy as np
from collections import defaultdict
rng = np.random.default_rng(0); P = {x["fen"]: x for x in json.load(open("generic_features.json"))}
Y = {}
for ln in (5000, 20000, 80000):
    d = defaultdict(list)
    for x in json.load(open(f"levels_{ln}.json")): d[x["fen"]].append(x["res"])
    Y[ln] = d
F = list(Y[5000]); ty = np.array([P[f]["type"] for f in F]); y = {l: np.array([np.mean(Y[l][f]) for f in F]) for l in Y}
def a(m):  # win_rate_params: internal units per displayed pawn
    m = min(max(m, 17), 78) / 58; return ((-142.72052667*m + 372.35176398)*m - 340.71073572)*m + 415.23490212
cpv = np.array([P[f]["eval"] for f in F]) / 100; raw = cpv * np.array([a(P[f]["material"]) for f in F]) / 300; pred = np.array([P[f]["pred"] for f in F])
sk = ["".join(str(b.piece_at(s)) if b.piece_type_at(s) in (1, 6) else "." for s in chess.SQUARES) for b in map(chess.Board, F)]
g = np.unique(sk, return_inverse=True)[1]; G = [np.flatnonzero(g == k) for k in range(g.max() + 1)]
bs = [np.concatenate([G[k] for k in rng.integers(0, len(G), len(G))]) for _ in range(1500)]; al = np.arange(len(F))
pc = np.array([len(b.pieces(1, True)) + len(b.pieces(1, False)) for b in map(chess.Board, F)], float)
print("raw score by type:"); [print(f"  {l:6d} " + "  ".join(f"{t} {y[l][ty==t].mean():.3f}" for t in "QRBN")) for l in y]
def gap(t, c, i, q): return np.linalg.lstsq(np.c_[np.ones(len(F)), c, c**2, pc, ty == "Q", ty == "B", ty == "N"][i], t[i], rcond=None)[0][4 + q]
for name, c in (("displayed cp", cpv), ("internal units", raw), ("predicted score", pred)):
    print(f"queen minus rook, controlling {name} and pawn count")
    for lab, t in [(str(l), y[l]) for l in y] + [("change 20k->80k", y[80000] - y[20000])]:
        print(f"  {lab:16s} {gap(t, c, al, 0):+.3f} [%+.3f,%+.3f]" % tuple(np.percentile([gap(t, c, i, 0) for i in bs], [2.5, 97.5])))
