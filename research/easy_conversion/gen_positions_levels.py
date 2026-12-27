"""Positions across eval levels (side to move >= 0), sampled every 6 plies from self-play."""
import random, json, sys, chess, chess.engine
from multiprocessing import Pool
from common import open_engine, cp

BUCKETS = [(0, 100), (100, 250), (250, 500), (500, 1000)]

def one_game(seed):
    rng = random.Random(seed); eng = open_engine(wdl=False); board = chess.Board(); out = []
    try:
        for ply in range(110):
            if board.is_game_over(): break
            if ply < 12:
                infos = eng.analyse(board, chess.engine.Limit(depth=8), multipv=4)
                best = cp(infos[0]["score"], board.turn)
                mv = rng.choice([i for i in infos if best - cp(i["score"], board.turn) <= 100])["pv"][0]
            else:
                info = eng.analyse(board, chess.engine.Limit(nodes=20000))
                s = cp(info["score"], board.turn)
                if ply >= 14 and ply % 6 == seed % 6 and 0 <= s < 1000:
                    out.append({"fen": board.fen(), "eval": s})
                mv = info["pv"][0]
            board.push(mv)
    finally:
        eng.quit()
    return out

if __name__ == "__main__":
    with Pool(4) as p:
        allpos = [x for g in p.map(one_game, range(5000, 5000 + int(sys.argv[1]))) for x in g]
    rng = random.Random(1); sel = []
    for lo, hi in BUCKETS:
        b = [x for x in allpos if lo <= x["eval"] < hi]; rng.shuffle(b); sel += b[:int(sys.argv[2])]
        print(f"bucket {lo}-{hi}: {len(b)} available")
    json.dump(sel, open("positions_levels.json", "w"), indent=0)
    print(len(sel), "selected")
