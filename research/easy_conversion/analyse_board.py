"""Can plain board features learn the difficulty that eval leaves open? argv: deep.json"""
import contextlib, io, json, sys, numpy as np, chess
deep = json.load(open(sys.argv[1])); sys.argv = ["x", "good_positions.json", "good_proof.json", "good_games_5k.json"]
with contextlib.redirect_stdout(io.StringIO()): exec(open("analyse_proof.py").read(), globals())
def feats(fen, s):
    b = chess.Board(fen); L = s > 0; D = not L; v = []
    for t in range(1, 6): v += [len(b.pieces(t, L)), len(b.pieces(t, D))]
    def passed(c): return sum(not any(abs(chess.square_file(q) - chess.square_file(p)) <= 1 and ((q > p) if c else (q < p)) and chess.square_rank(q) != chess.square_rank(p) for q in b.pieces(1, not c)) for p in b.pieces(1, c))
    files = lambda c: {chess.square_file(p) for p in b.pieces(1, c)}
    bl, bd = b.pieces(3, L), b.pieces(3, D); col = lambda q: (chess.square_file(q) + chess.square_rank(q)) & 1
    v += [passed(L), passed(D), len(files(L)), len(files(D)), len(files(L) & files(D)), int(len(bl) == 1 and len(bd) == 1 and col(list(bl)[0]) != col(list(bd)[0])), b.fullmove_number, b.turn == L]
    for c in (L, D): kq = b.king(c); v += [sum(1 for q in b.attacks(kq) if b.is_attacked_by(not c, q)), len(b.attacks(kq))]
    return v
Z = np.array([feats(*P[i]) for i in k], float); X = np.c_[B, np.array([deep[i] for i in k], float)]; ss = lambda i: ((y[i] - y[i].mean())**2).sum()
pi = rng.permutation(len(y))
for lin in (False, True):
    e0 = (y - cv(X, lin))**2
    for n, Q in (("board features", Z), ("shuffled (control)", Z[pi])):
        e = (y - cv(np.c_[X, Q], lin))**2; d = [(e0[i].sum() - e[i].sum()) / ss(i) for i in bs]
        print("linear       " if lin else "boosted trees", f"{n:20s} R2 {1 - e0.sum()/ss(A):.3f} -> {1 - e.sum()/ss(A):.3f}  gain {(e0.sum() - e.sum())/ss(A):+.3f} [%+.3f, %+.3f]" % tuple(np.percentile(d, [2.5, 97.5])))
