"""At equal eval, does conversion depend on endgame type? Same random king+pawn skeletons,
one piece per side of the same type (Q/R/B/N). The leader has one extra pawn.
Usage: exp_endgame.py gen | play <leader_nodes> <defender_nodes> <games> <out.json>"""
import json, random, sys, chess, chess.engine
from multiprocessing import Pool
from common import open_engine, cp
TYPES = {"Q": chess.QUEEN, "R": chess.ROOK, "B": chess.BISHOP, "N": chess.KNIGHT}
BUCKETS = [(50, 100), (100, 150), (150, 250), (250, 400)]
CAP = 40    # positions per type and bucket

def gen(seed):
    rng = random.Random(seed); eng = open_engine(hash_mb=32); out = []
    try:
        for _ in range(45):
            b = chess.Board(None); n = rng.choice([2, 3, 4])          # defender pawns; leader has n+1
            for col, k in ((chess.WHITE, n + 1), (chess.BLACK, n)):
                for f in rng.sample(range(8), k):
                    r = rng.choice([1, 1, 2, 2, 3, 3, 4]); r = r if col else 7 - r
                    if b.piece_at(chess.square(f, r)) is None: b.set_piece_at(chess.square(f, r), chess.Piece(chess.PAWN, col))
            if len(b.pieces(1, True)) != n + 1 or len(b.pieces(1, False)) != n: continue
            free = [s for s in chess.SQUARES if not b.piece_at(s)]; rng.shuffle(free)
            wk = next(s for s in free if chess.square_rank(s) <= 2); bk = next(s for s in free if chess.square_rank(s) >= 5)
            free = [s for s in free if s not in (wk, bk)]
            b.set_piece_at(wk, chess.Piece(6, True)); b.set_piece_at(bk, chess.Piece(6, False))
            wp, bp = free[0], free[1]; b.turn = rng.random() < .5
            for t, pt in TYPES.items():
                c = b.copy(); c.set_piece_at(wp, chess.Piece(pt, True)); c.set_piece_at(bp, chess.Piece(pt, False))
                if not c.is_valid() or c.is_check() or any(c.is_capture(m) for m in c.legal_moves): continue
                if not 20 <= cp(eng.analyse(c, chess.engine.Limit(nodes=5000))["score"], True) <= 500: continue
                eng.configure({"Clear Hash": None}); i = eng.analyse(c, chess.engine.Limit(nodes=300000))
                s = cp(i["score"], True)
                if 50 <= s < 400:
                    out.append({"fen": c.fen(), "type": t, "eval": s, "pred": i["wdl"].white().expectation()})
    finally:
        eng.quit()
    return out

def play(a):
    p, seed, ln, dn = a; rng = random.Random(seed); L, D = open_engine(wdl=False), open_engine(wdl=False)
    try:
        b = chess.Board(p["fen"]); hi = 0; res = 0.5; ply = 0
        for ply in range(300):
            o = b.outcome(claim_draw=True)
            if o: res = 0.5 if o.winner is None else float(o.winner); break
            e, n = (L, ln) if b.turn else (D, dn)
            r = e.play(b, chess.engine.Limit(nodes=rng.randint(int(.7 * n), int(1.3 * n))), info=chess.engine.INFO_SCORE)
            # Only adjudicate near-certain wins: queen endgames can still be perpetuals at +7.
            s = cp(r.info["score"], True) if "score" in r.info else 0
            hi = (max(hi, 0) + 1 if s >= 1500 else min(hi, 0) - 1 if s <= -1500 else 0)
            if abs(hi) >= 6: res = float(hi > 0); break
            b.push(r.move)
        return {**p, "res": res, "plies": ply}
    finally:
        L.quit(); D.quit()

if __name__ == "__main__":
    with Pool(4) as pool:
        if sys.argv[1] == "gen":
            al = [x for r in pool.imap_unordered(gen, range(80)) for x in r]; sel = []
            random.Random(0).shuffle(al)
            for t in TYPES:
                for lo, hi in BUCKETS:
                    c = [x for x in al if x["type"] == t and lo <= x["eval"] < hi]; sel += c[:CAP]
                    print(t, lo, hi, len(c))
            json.dump(sel, open("endgame_positions.json", "w"))
        else:
            ln, dn, g = map(int, sys.argv[2:5]); pos = json.load(open("endgame_positions.json"))
            res = pool.map(play, [(p, 7919 * i + k, ln, dn) for i, p in enumerate(pos) for k in range(g)], chunksize=2)
            json.dump(res, open(sys.argv[5], "w")); print(len(res), "games")
