"""Paired: identical kings, pawns and piece squares, only the piece type differs.
Keeps a skeleton only if all four versions are quiet. Leader is a pawn up."""
import random, time, chess, chess.engine, numpy as np
from common import open_engine, cp
from exp_endgame import TYPES
rng = random.Random(12345); eng = open_engine(); rows = []; tries = 0; t0 = time.time()
while len(rows) < 200 and time.time() - t0 < 60:
    tries += 1; b = chess.Board(None); n = rng.choice([2, 3, 4])
    for col, k in ((True, n + 1), (False, n)):
        for f in rng.sample(range(8), k):
            r = rng.choice([1, 1, 2, 2, 3, 3, 4]); b.set_piece_at(chess.square(f, r if col else 7 - r), chess.Piece(1, col))
    if len(b.pieces(1, True)) != n + 1 or len(b.pieces(1, False)) != n: continue
    free = [s for s in chess.SQUARES if not b.piece_at(s)]; rng.shuffle(free)
    wk = next(s for s in free if chess.square_rank(s) <= 2); bk = next(s for s in free if chess.square_rank(s) >= 5)
    wp, bp = [s for s in free if s not in (wk, bk)][:2]
    b.set_piece_at(wk, chess.Piece(6, True)); b.set_piece_at(bk, chess.Piece(6, False)); b.turn = rng.random() < .5
    vs = {}
    for t, pt in TYPES.items():
        c = b.copy(); c.set_piece_at(wp, chess.Piece(pt, True)); c.set_piece_at(bp, chess.Piece(pt, False)); o = c.copy(); o.turn = not c.turn
        if c.is_valid() and o.is_valid() and not any(x.is_capture(m) for x in (c, o) for m in x.legal_moves): vs[t] = c
    if len(vs) == 4: rows.append({t: cp(eng.analyse(c, chess.engine.Limit(nodes=10000), game=object())["score"], True) for t, c in vs.items()})
eng.quit(); print(len(rows), "skeletons,", tries, "tries")
for t in TYPES:
    v = np.array([r[t] for r in rows])
    print(f"{t}: median eval {np.median(v):5.0f}  |eval|<=20: {100*np.mean(abs(v)<=20):3.0f}%   50..400: {100*np.mean((v>=50)&(v<400)):3.0f}%   >=100: {100*np.mean(v>=100):3.0f}%   >=400: {100*np.mean(v>=400):3.0f}%   <=-50: {100*np.mean(v<=-50):3.0f}%")
