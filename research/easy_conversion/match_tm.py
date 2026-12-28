"""Same engine, same total node bank (+increment) for both sides; only the spending rule differs.
argv: out.json bank inc first n rule [rule ...]. The rule sees only our own previous score (known before searching)."""
import json, math, os, random, sys, chess, chess.engine
from multiprocessing import Pool
from common import open_engine, cp
from match2 import report
W = []
def slope(v, b=50):
    f = lambda x: 1 / (1 + math.exp(-x / b)); w, l = f(v - 100), f(-v - 100); return 4 * (w * (1 - w) + l * (1 - l))
RULE = {"flat": lambda v: 1.0, "slope": lambda v: .4 + .8 * slope(v), "cut200": lambda v: 1.15 if abs(v) < 200 else .5, "reverse": lambda v: .7 if abs(v) < 200 else 1.5}
def game(fen, rule, white, bank, inc, seed):
    while len(W) < 2: W.append(open_engine(wdl=False))
    r = random.Random(seed); b = chess.Board(fen); left = {True: bank, False: bank}; last = {True: 0, False: 0}; used = {True: 0, False: 0}; gid = object(); hi = lo = dr = 0; res = .5
    for ply in range(300):
        o = b.outcome(claim_draw=True)
        if o: res = 0.5 if o.winner is None else float(o.winner == white); break
        me = b.turn == white; f = RULE[rule](last[me]) if me else 1.0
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
