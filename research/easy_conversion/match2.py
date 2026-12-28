"""Patched vs base from distinct openings, both colours. Engines are kept alive between games.
argv: out.json nodesA nodesB first_opening n_openings policy [policy ...]   policy = Opt=V+Opt=V ; nodesA is the patched side.
Results are appended in blocks, so a run can be inspected at any time."""
import json, math, os, random, sys, chess, chess.engine, numpy as np
from multiprocessing import Pool
from common import open_engine, cp, outcome, bare_king_win
Lim = chess.engine.Limit; INFO = chess.engine.INFO_SCORE; W = {}
def game(fen, pol, white, na, nb, seed):
    for k in ("A:" + pol, "base"):   # separate process even when pol is "base": sharing one would share the hash
        if k not in W:
            W[k] = open_engine(wdl=False)
            if "=" in k: W[k].configure({a: int(v) for a, v in (x.split("=") for x in k[2:].split("+"))})
    A, B = W["A:" + pol], W["base"]; r = random.Random(seed); b = chess.Board(fen); hi = lo = dr = 0; gid = object()
    for ply in range(300):
        o = outcome(b)
        if o: return 0.5 if o.winner is None else float(o.winner == white)
        if bare_king_win(b, white): return 1.0
        if bare_king_win(b, not white): return 0.0
        me = b.turn == white; n = na if me else nb
        x = (A if me else B).play(b, Lim(nodes=int(n * r.uniform(.8, 1.2))), info=INFO, game=gid)
        s = cp(x.info["score"], white) if "score" in x.info else 0
        hi, lo, dr = (hi + 1 if s >= 600 else 0), (lo + 1 if s <= -600 else 0), (dr + 1 if abs(s) <= 8 and ply > 50 else 0)
        if hi >= 6: return 1.0
        if lo >= 6: return 0.0
        if dr >= 10: return 0.5
        b.push(x.move)
    return 0.5
def pair(a):
    fen, pol, na, nb, s = a
    return pol, (game(fen, pol, True, na, nb, 2 * s) + game(fen, pol, False, na, nb, 2 * s + 1)) / 2
def report(d):
    elo = lambda s: -400 * math.log10(1 / min(max(s, 1e-3), .999) - 1)
    for p, v in d.items():
        v = np.array(v); m, se = v.mean(), v.std(ddof=1) / len(v)**.5
        print(f"  {p:34s} {2*len(v):6d} games  Elo {elo(m):+6.1f} [{elo(m-1.96*se):+6.1f},{elo(m+1.96*se):+6.1f}]  LOS {100*0.5*(1+math.erf((m-.5)/se/2**.5)):5.1f}%", flush=True)
if __name__ == "__main__":
    out, na, nb, a, n = sys.argv[1], *map(int, sys.argv[2:6]); O = json.load(open(os.environ.get("OPENINGS", "openings.json")))[a:a + n]
    d = json.load(open(out)) if os.path.exists(out) else {}
    with Pool(4) as pool:
        for i, (p, s) in enumerate(pool.imap_unordered(pair, [(f, p, na, nb, a + i) for i, f in enumerate(O) for p in sys.argv[6:]], chunksize=1)):
            d.setdefault(p, []).append(s)
            if i % 200 == 199: json.dump(d, open(out, "w"))
    json.dump(d, open(out, "w")); report(d)
