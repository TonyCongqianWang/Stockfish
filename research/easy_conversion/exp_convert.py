"""Conversion with less time: the side ahead (+120..+250 cp) plays the variant with few nodes against base with more.
Paired: every variant and base play the same positions with the same seeds.
argv: gen count file [seed] | play out.json positions.json leader_nodes defender_nodes variant [variant ...]"""
import json, random, sys, chess, chess.engine, numpy as np
from multiprocessing import Pool
from common import open_engine, cp
from match2 import game
Lim = chess.engine.Limit
def gen(a):
    seed, n = a; r = random.Random(seed); e = open_engine(wdl=False); out = {}
    while len(out) < n:
        b = chess.Board()
        for _ in range(r.randint(10, 40)):          # openings to middlegames; larger slips than gen_openings allows
            if b.is_game_over(): break
            i = e.analyse(b, Lim(nodes=1500), multipv=6); t = cp(i[0]["score"], b.turn)
            if abs(t) > 300: break
            b.push(r.choice([x for x in i if t - cp(x["score"], b.turn) <= (120 if r.random() < .2 else 30)])["pv"][0])
        if not b.is_game_over() and 120 <= abs(cp(e.analyse(b, Lim(nodes=50000))["score"], True)) <= 250:
            out[b.fen()] = cp(e.analyse(b, Lim(nodes=50000))["score"], True)
    e.quit(); return list(out.items())
def one(a):
    i, fen, s, v, nl, nd = a; return v, i, game(fen, v, s > 0, nl, nd, 9_000_000 + i)
if __name__ == "__main__":
    if sys.argv[1] == "gen":
        k = int(sys.argv[2]) // 16 + 1
        with Pool(4) as p: o = sorted({tuple(x) for r in p.imap_unordered(gen, [(int(sys.argv[4] if len(sys.argv) > 4 else 5000) + s, k) for s in range(16)]) for x in r})
        random.Random(0).shuffle(o); json.dump(o, open(sys.argv[3], "w"), indent=0); print(len(o), "positions")
    else:
        P = json.load(open(sys.argv[3])); nl, nd = int(sys.argv[4]), int(sys.argv[5]); V = ["base"] + sys.argv[6:]; d = {v: [None] * len(P) for v in V}
        try: old = json.load(open(sys.argv[2]))      # reuse finished variants
        except FileNotFoundError: old = {}
        d.update({v: old[v] for v in V if v in old})
        with Pool(4) as p:
            for v, i, r in p.imap_unordered(one, [(i, f, s, v, nl, nd) for i, (f, s) in enumerate(P) for v in V if v not in old]): d[v][i] = r
        json.dump(d, open(sys.argv[2], "w")); b = np.array(d["base"]); print(f"leader {nl} vs defender {nd}, {len(P)} positions; base leader score {b.mean():.3f}")
        for v in V[1:]:
            x = np.array(d[v]) - b; se = x.std(ddof=1) / len(x)**.5; print(f"  {v:22s} change in leader's score {x.mean():+.4f} [{x.mean()-1.96*se:+.4f}, {x.mean()+1.96*se:+.4f}]")
