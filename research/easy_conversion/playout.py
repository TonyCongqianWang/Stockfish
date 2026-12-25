"""Play each candidate out. The winning side ('us') is time-starved (random small node
budget per move); the defender is stronger. Score is from our POV (1 / 0.5 / 0)."""
import json, random, sys, chess, chess.engine
from multiprocessing import Pool
from common import open_engine, cp

US_NODES = (150, 800)        # simulated time pressure
OPP_NODES = (8000, 16000)
MAX_PLIES = 200

def play(fen, first, seed, us_nodes):
    rng = random.Random(seed)
    a, b = open_engine(wdl=False), open_engine(wdl=False)
    try:
        board = chess.Board(fen); us = board.turn
        board.push_uci(first)
        streak_win = streak_loss = streak_draw = 0
        for ply in range(MAX_PLIES):
            o = board.outcome(claim_draw=True)
            if o:
                return 0.5 if o.winner is None else float(o.winner == us)
            if board.turn == us:
                r = a.play(board, chess.engine.Limit(nodes=rng.randint(*us_nodes)))
            else:
                r = b.play(board, chess.engine.Limit(nodes=rng.randint(*OPP_NODES)),
                           info=chess.engine.INFO_SCORE)
                s = cp(r.info["score"], us) if "score" in r.info else 0
                streak_win = streak_win + 1 if s >= 700 else 0
                streak_loss = streak_loss + 1 if s <= -700 else 0
                streak_draw = streak_draw + 1 if abs(s) <= 15 and ply > 60 else 0
                if streak_win >= 4: return 1.0
                if streak_loss >= 4: return 0.0
                if streak_draw >= 10: return 0.5
            board.push(r.move)
        return 1.0 if s >= 300 else 0.0 if s <= -300 else 0.5
    finally:
        a.quit(); b.quit()

def job(args):
    pi, mv, fen, g, us_nodes, opp = args
    global OPP_NODES
    OPP_NODES = opp
    return pi, mv, play(fen, mv, hash((pi, mv, g, us_nodes)) & 0xffffffff, us_nodes)

if __name__ == "__main__":
    mode = sys.argv[1]            # 'pressure' or 'strong'
    games = int(sys.argv[2])
    CONFIGS = {"pressure": ((150, 800), (8000, 16000)), "strong": ((8000, 16000), (8000, 16000)),
               "mild": ((300, 1200), (800, 2500)), "sym": ((200, 1000), (200, 1000))}
    us_nodes, opp = CONFIGS[mode]
    res = json.load(open("metrics.json"))
    jobs = [(pi, c["move"], r["fen"], g, us_nodes, opp)
            for pi, r in enumerate(res) if len(r["cands"]) >= 2
            for c in r["cands"] for g in range(games)]
    out = {}
    with Pool(4) as pool:
        for pi, mv, s in pool.imap_unordered(job, jobs, chunksize=2):
            out.setdefault(f"{pi}:{mv}", []).append(s)
    json.dump(out, open(f"playout_{mode}.json", "w"))
    print(mode, len(jobs), "games")
