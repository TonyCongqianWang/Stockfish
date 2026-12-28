"""How often did outcome(claim_draw=True) end a game that was not actually drawn? Replays games with the correct rule.
argv: match|convert first n nodesA nodesB"""
import json, random, sys, chess, chess.engine, numpy as np
from multiprocessing import Pool
from common import open_engine, cp
Lim = chess.engine.Limit; INFO = chess.engine.INFO_SCORE; W = []
def drawn(b): return b.is_repetition(3) or b.halfmove_clock >= 100
def game(a):
    fen, white, na, nb, seed = a
    while len(W) < 2: W.append(open_engine(wdl=False))
    r = random.Random(seed); b = chess.Board(fen); hi = lo = dr = 0; gid = object(); old = None; at = None; s = 0; res = .5
    for ply in range(300):
        o = b.outcome()
        if o: res = 0.5 if o.winner is None else float(o.winner == white); break
        if old is None and b.outcome(claim_draw=True): old, at = .5, s
        if drawn(b): break
        me = b.turn == white
        x = W[0 if me else 1].play(b, Lim(nodes=int((na if me else nb) * r.uniform(.8, 1.2))), info=INFO, game=gid)
        s = cp(x.info["score"], white) if "score" in x.info else 0
        hi, lo, dr = (hi + 1 if s >= 600 else 0), (lo + 1 if s <= -600 else 0), (dr + 1 if abs(s) <= 8 and ply > 50 else 0)
        if hi >= 6: res = 1.0; break
        if lo >= 6: res = 0.0; break
        if dr >= 10: break
        b.push(x.move)
    return (res if old is None else old), res, at
if __name__ == "__main__":
    k, a, n, na, nb = sys.argv[1], *map(int, sys.argv[2:6])
    if k == "match": J = [(f, c, na, nb, 2 * (a + i) + (not c)) for i, f in enumerate(json.load(open("openings.json"))[a:a + n]) for c in (True, False)]
    else: J = [(f, s > 0, na, nb, 9_000_000 + a + i) for i, (f, s) in enumerate(json.load(open("convert2_pos_a.json"))[a:a + n])]
    with Pool(4) as p: R = p.map(game, J, chunksize=1)
    o, t = np.array([x[0] for x in R]), np.array([x[1] for x in R]); at = np.array([abs(x[2]) for x in R if x[2] is not None and x[0] != x[1]])
    print(f"{k} {na}/{nb}: {len(R)} games | old rule: mean {o.mean():.3f}, draws {100*(o==.5).mean():.0f}% | correct rule: mean {t.mean():.3f}, draws {100*(t==.5).mean():.0f}% | wrong results {100*(o!=t).mean():.1f}%, their median |eval| when cut off {np.median(at) if len(at) else 0:.0f} cp")
