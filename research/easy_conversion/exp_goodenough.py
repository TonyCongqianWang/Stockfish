"""Conversion from clearly better positions, where 'good enough' (+3.5) is a realistic target.
argv: gen count out.json seed | play positions.json out.json leader_nodes defender_nodes games_per_position
Games stop at +15 for 4 leader moves (not at +6), at a dead draw, or by rule. Stores score and leader moves needed."""
import json, random, sys, chess, chess.engine, numpy as np
from multiprocessing import Pool
from common import open_engine, cp, outcome, bare_king_win
Lim = chess.engine.Limit; INFO = chess.engine.INFO_SCORE; W = []
def gen(a):
    seed, n = a; r = random.Random(seed); e = open_engine(wdl=False); out = {}; cnt = {}
    while len(out) < n:
        b = chess.Board()
        for ply in range(90):
            i = e.analyse(b, Lim(nodes=1500), multipv=5); t = cp(i[0]["score"], b.turn)
            if abs(t) > 700: break
            if ply > 12 and 220 <= abs(t) <= 600:
                s = cp(e.analyse(b, Lim(nodes=60000))["score"], True); k = (abs(s) - 250) // 75
                if 250 <= abs(s) < 550 and cnt.get(k, 0) < n / 4 + 1: out[b.fen()] = s; cnt[k] = cnt.get(k, 0) + 1; break
            b.push(r.choice([x for x in i if t - cp(x["score"], b.turn) <= (150 if r.random() < .15 else 30)])["pv"][0])
            if b.is_game_over(): break
    e.quit(); return list(out.items())
def game(a):
    i, g, fen, s, nl, nd = a
    while len(W) < 2: W.append(open_engine(wdl=False))
    lead = s > 0; r = random.Random(1000 * i + g); b = chess.Board(fen); gid = object(); hi = lo = dr = mv = 0
    for ply in range(300):
        o = outcome(b)
        if o: return i, (0.5 if o.winner is None else float(o.winner == lead)), mv
        if bare_king_win(b, lead): return i, 1.0, mv
        if bare_king_win(b, not lead): return i, 0.0, mv
        me = b.turn == lead; mv += me
        x = W[0 if me else 1].play(b, Lim(nodes=int((nl if me else nd) * r.uniform(.8, 1.2))), info=INFO, game=gid)
        v = cp(x.info["score"], lead) if "score" in x.info else 0
        if me: hi = hi + 1 if v >= 1500 else 0
        lo = lo + 1 if v <= -600 else 0; dr = dr + 1 if abs(v) <= 8 and ply > 30 else 0
        if hi >= 4: return i, 1.0, mv
        if lo >= 6: return i, 0.0, mv
        if dr >= 10: return i, 0.5, mv
        b.push(x.move)
    return i, 0.5, mv
if __name__ == "__main__":
    if sys.argv[1] == "gen":
        k = int(sys.argv[2]) // 16 + 1
        with Pool(4) as p: o = sorted({tuple(x) for q in p.imap_unordered(gen, [(int(sys.argv[4]) + s, k) for s in range(16)]) for x in q})
        random.Random(0).shuffle(o); json.dump(o, open(sys.argv[3], "w"), indent=0); print(len(o), "positions")
    else:
        P = json.load(open(sys.argv[2])); nl, nd, G = map(int, sys.argv[4:7]); R = [[] for _ in P]
        with Pool(4) as p:
            for i, y, m in p.imap_unordered(game, [(i, g, f, s, nl, nd) for i, (f, s) in enumerate(P) for g in range(G)]): R[i].append([y, m])
        json.dump(R, open(sys.argv[3], "w")); s = np.array([abs(x[1]) for x in P]); y = np.array([np.mean([z[0] for z in q]) for q in R]); m = np.array([np.mean([z[1] for z in q]) for q in R])
        print(f"leader {nl} vs {nd}:", "  ".join(f"[{a}-{a+75}) {y[(s >= a) & (s < a + 75)].mean():.3f}/{m[(s >= a) & (s < a + 75)].mean():.0f}mv" for a in range(250, 550, 75)), flush=True)
