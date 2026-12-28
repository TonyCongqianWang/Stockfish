"""Value of extra thinking: expected-score gain of a 4x longer search, at self-play positions. argv: first n_games out"""
import json, random, statistics as st, sys, chess, chess.engine
from multiprocessing import Pool
from common import open_engine, cp
Lim = chess.engine.Limit; LO, HI, REF = 5000, 20000, 300000
V = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 0}; O = json.load(open("openings.json"))
def srch(e, b, n, g):
    s, m, w = [], [], None
    with e.analysis(b, Lim(nodes=n), game=g) as a:
        for i in a:
            if "score" in i and i.get("pv") and "upperbound" not in i and "lowerbound" not in i:
                s.append(cp(i["score"], b.turn)); m.append(i["pv"][0]); w = i["wdl"].pov(b.turn)
        return a.wait().move, s, m, w
def run(a):
    seed = a; r = random.Random(seed); G, E = open_engine(hash_mb=16), open_engine(hash_mb=64); b = chess.Board(O[seed % len(O)]); g = object(); prev = {}; out = []
    try:
        for ply in range(160):
            if b.is_game_over(claim_draw=True): break
            mv, s, m, w = srch(G, b, LO, g)          # in-game search, warm hash, like real play
            if not s: break
            if r.random() < .3 and b.legal_moves.count() > 1 and abs(s[-1]) < 900:
                c = b.copy(); m2 = E.play(c, Lim(nodes=HI), game=object()).move; m1 = E.play(c, Lim(nodes=LO), game=object()).move
                val = {}
                for x in {m1, m2} if m1 != m2 else ():
                    d = c.copy(); d.push(x)
                    if d.is_game_over(): val[x] = 1.0 if d.is_checkmate() else .5
                    else: val[x] = E.analyse(d, Lim(nodes=REF), game=object())["wdl"].pov(b.turn).expectation()
                k = max(4, len(s) // 2); last = next((len(m) - 1 - i for i in range(len(m) - 1, -1, -1) if m[i] != m[-1]), len(m))
                out.append({"game": seed, "ply": ply, "gain": (val[m2] - val[m1]) if val else 0.0, "score": s[-1], "win": w.wins / 1000, "draw": w.draws / 1000, "loss": w.losses / 1000,
                            "changes": sum(x != y for x, y in zip(m[-k:], m[-k + 1:])), "since_change": last, "drop_prev": s[-1] - prev.get(b.turn, s[-1]), "drop_in": s[-1] - s[max(0, len(s) - 4)], "vol": st.pstdev(s[-k:]),
                            "material": sum(V[p.piece_type] for p in b.piece_map().values()), "legal": b.legal_moves.count(), "bm_capture": int(b.is_capture(m[-1])), "check": int(b.is_check()), "depth": len(s), "r50": b.halfmove_clock})
            prev[b.turn] = s[-1]
            if abs(s[-1]) > 900: break
            b.push(mv)
        return out
    finally: G.quit(); E.quit()
if __name__ == "__main__":
    a, n = int(sys.argv[1]), int(sys.argv[2])
    with Pool(4) as p: d = [x for r in p.imap_unordered(run, range(a, a + n)) for x in r]
    json.dump(d, open(sys.argv[3], "w")); print(len(d), "positions, moves differ:", sum(x["gain"] != 0 for x in d))
