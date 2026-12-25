"""Generate positions where the side to move is clearly better (+150..+450 cp).
Openings are diversified by sampling from a shallow MultiPV for the first plies."""
import random, json, sys, chess, chess.engine
from multiprocessing import Pool
from common import open_engine, cp

def one_game(seed):
    rng = random.Random(seed)
    eng = open_engine()
    board = chess.Board()
    out = None
    try:
        for ply in range(120):
            if board.is_game_over():
                break
            if ply < 12:
                infos = eng.analyse(board, chess.engine.Limit(depth=8), multipv=4)
                best = cp(infos[0]["score"], board.turn)
                ok = [i for i in infos if best - cp(i["score"], board.turn) <= 100]
                mv = rng.choice(ok)["pv"][0]
            else:
                info = eng.analyse(board, chess.engine.Limit(nodes=30000))
                s = cp(info["score"], board.turn)
                if ply >= 18 and 150 <= s <= 450:
                    out = {"fen": board.fen(), "eval": s, "seed": seed}
                    break
                mv = info["pv"][0]
            board.push(mv)
    finally:
        eng.quit()
    return out

if __name__ == "__main__":
    n0, n = int(sys.argv[1]), int(sys.argv[2])
    with Pool(4) as p:
        res = [r for r in p.map(one_game, range(n0, n0 + n)) if r]
    seen, uniq = set(), []
    for r in res:
        if r["fen"] not in seen:
            seen.add(r["fen"]); uniq.append(r)
    json.dump(uniq, open("positions.json", "w"), indent=1)
    print(len(uniq), "positions")
