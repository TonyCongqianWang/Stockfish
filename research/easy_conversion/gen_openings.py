"""Distinct slightly unbalanced openings (|eval| 40..130 cp), for matches. argv: count [seed_offset outfile]"""
import json, random, sys, chess, chess.engine
from multiprocessing import Pool
from common import open_engine, cp
def run(a):
    seed, n = a; r = random.Random(seed); e = open_engine(wdl=False); out = {}
    while len(out) < n:
        b = chess.Board()
        for _ in range(r.choice([8, 9, 10, 11])):
            i = e.analyse(b, chess.engine.Limit(nodes=1500), multipv=6); t = cp(i[0]["score"], b.turn)
            b.push(r.choice([x for x in i if t - cp(x["score"], b.turn) <= 90])["pv"][0])
        if not b.is_game_over() and 40 <= abs(cp(e.analyse(b, chess.engine.Limit(nodes=20000))["score"], True)) <= 130: out[b.fen()] = 1
    e.quit(); return list(out)
if __name__ == "__main__":
    S0, F = (int(sys.argv[2]), sys.argv[3]) if len(sys.argv) > 3 else (0, "openings.json"); k = int(sys.argv[1]) // 16 + 1
    with Pool(4) as p: o = sorted({f for x in p.imap_unordered(run, [(s + S0, k) for s in range(16)]) for f in x})
    random.Random(0).shuffle(o); json.dump(o, open(F, "w"), indent=0); print(len(o))
