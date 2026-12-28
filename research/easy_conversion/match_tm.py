"""Same engine, same total node bank (+increment) for both sides; only the spending rule differs.
argv: out.json bank inc first n rule [rule ...]. The rule sees only our own previous score (known before searching)."""
import json, math, os, random, sys, chess, chess.engine
from multiprocessing import Pool
from common import open_engine, cp
from match2 import report
W = []
def slope(v, b=50):
    f = lambda x: 1 / (1 + math.exp(-x / b)); w, l = f(v - 100), f(-v - 100); return 4 * (w * (1 - w) + l * (1 - l))
PV = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 0}
def openness(cpv, board):
    """W(1-W) + L(1-L) from Stockfish's own win_rate_params: how undecided the result still is."""
    m = min(max(sum(PV[p.piece_type] for p in board.piece_map().values()), 17), 78) / 58
    a = ((-142.72052667*m + 372.35176398)*m - 340.71073572)*m + 415.23490212; b = ((5.93832785*m + 15.61267078)*m - 30.57816876)*m + 69.63866711
    v = max(-3000, min(3000, cpv)) * a / 100; W, L = 1 / (1 + math.exp((a - v) / b)), 1 / (1 + math.exp((a + v) / b)); return W * (1 - W) + L * (1 - L)
# measured value of time ~ open/(open+.03) (value_time_results.txt); with diminishing returns, spend ~ value^0.6
def spend(v, bd, k): o = openness(v, bd); return max(.25, k * 1.9 * (o / (o + .03)) ** .6)
BRULE = {"open": lambda v, bd: spend(v, bd, 1.0), "open_strong": lambda v, bd: spend(v, bd, 1.4), "front1.5": lambda v, bd: 1.5,
         # play fast in one situation only: where does speed cost points?
         "fast_winning": lambda v, bd: .3 if v >= 230 else 1.0, "fast_equal": lambda v, bd: .3 if abs(v) <= 6 else 1.0, "fast_losing": lambda v, bd: .3 if v <= -230 else 1.0}
RULE = {"flat": lambda v: 1.0, "slope": lambda v: .4 + .8 * slope(v), "cut200": lambda v: 1.15 if abs(v) < 200 else .5, "reverse": lambda v: .7 if abs(v) < 200 else 1.5}
def game(fen, rule, white, bank, inc, seed):
    while len(W) < 2: W.append(open_engine(wdl=False))
    r = random.Random(seed); b = chess.Board(fen); left = {True: bank, False: bank}; last = {True: 60, False: 60}; used = {True: 0, False: 0}; gid = object(); hi = lo = dr = 0; res = .5
    for ply in range(300):
        o = b.outcome(claim_draw=True)
        if o: res = 0.5 if o.winner is None else float(o.winner == white); break
        me = b.turn == white; f = 1.0 if not me else BRULE[rule](last[me], b) if rule in BRULE else RULE[rule](last[me])
        left[me] += inc; n = int(min(.5 * left[me], (left[me] / 25 + .8 * inc) * f * r.uniform(.85, 1.15)))
        x = W[0 if me else 1].play(b, chess.engine.Limit(nodes=max(n, 200)), info=chess.engine.INFO_SCORE, game=gid)
        left[me] -= n; used[me] += n
        s = cp(x.info["score"], b.turn) if "score" in x.info else 0; last[me] = s; s = s if me else -s
        hi, lo, dr = (hi + 1 if s >= 600 else 0), (lo + 1 if s <= -600 else 0), (dr + 1 if abs(s) <= 8 and ply > 50 else 0)
        if hi >= 6: res = 1.0; break
        if lo >= 6: res = 0.0; break
        if dr >= 10: break
        b.push(x.move)
    return res, used[True], used[False]
def pair(a):
    fen, rule, bank, inc, s = a; g = [game(fen, rule, c, bank, inc, 2 * s + c) for c in (True, False)]
    return rule, (g[0][0] + g[1][0]) / 2, g[0][1] + g[1][1], g[0][2] + g[1][2]
if __name__ == "__main__":
    out, bank, inc, a, n = sys.argv[1], *map(int, sys.argv[2:6]); O = json.load(open("openings.json"))[a:a + n]
    d = json.load(open(out)) if os.path.exists(out) else {}; u = {}
    with Pool(4) as pool:
        for p, s, x, y in pool.imap_unordered(pair, [(f, p, bank, inc, a + i) for i, f in enumerate(O) for p in sys.argv[6:]], chunksize=1):
            d.setdefault(p, []).append(s); t = u.setdefault(p, [0, 0]); t[0] += x; t[1] += y
    json.dump(d, open(out, "w")); report(d); print("  nodes actually used, rule / opponent:", {k: round(v[0] / v[1], 3) for k, v in u.items()})
