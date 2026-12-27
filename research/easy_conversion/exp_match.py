"""Equal-budget engine match: patched vs base, both sides of each position (paired).
This is the primary test: engine play, same nodes for both, result = game score.
Usage: SF_ENGINE=<bin> python3 exp_match.py <pairs per position> <nodes> <policy,policy,...> <out.json>"""
import json, random, sys, chess, chess.engine
from multiprocessing import Pool
from common import open_engine, cp
import exp_round2 as r2

r2.GATE, r2.MARGIN = 50, 10
MAX_PLIES = 300

def mover(policy, eng, board, nodes, stats):
    """Return (move, score from side to move)."""
    if not policy.startswith("stab"):
        r = eng.play(board, chess.engine.Limit(nodes=nodes), info=chess.engine.INFO_SCORE)
        return r.move, cp(r.info["score"], board.turn) if "score" in r.info else None
    main = int(nodes * (0.85 if policy == "stab_verify" else 1.0))
    (best, s), stable, last = r2.single_pv_history(eng, board, main)
    if stable == best or s < r2.GATE:
        return best, s
    stats["trig"] += 1
    if policy == "stab_trust":
        s2 = last.get(stable, -10**6)
    else:
        i = eng.analyse(board, chess.engine.Limit(nodes=nodes - main), root_moves=[stable])
        s2 = cp(i["score"], board.turn)
    if s2 >= s - r2.MARGIN:
        stats["switch"] += 1
        return stable, s2
    return best, s

def play(args):
    fen, policy, leader, seed, nodes = args   # leader: patched engine plays the side to move in fen
    rng = random.Random(seed); a, b = open_engine(wdl=False), open_engine(wdl=False)
    stats = {"trig": 0, "switch": 0, "moves": 0}
    try:
        if policy.startswith("trap"): a.configure({"TrapPenalty": int(policy[4:])})
        if "=" in policy: a.configure({k: int(v) for k, v in (x.split("=") for x in policy.split("+"))})
        board = chess.Board(fen); me = board.turn if leader else not board.turn
        hi = lo = dr = 0; res = None
        for ply in range(MAX_PLIES):
            o = board.outcome(claim_draw=True)
            if o: res = 0.5 if o.winner is None else float(o.winner == me); break
            n = rng.randint(int(nodes * .8), int(nodes * 1.2))
            if board.turn == me:
                mv, s = mover(policy, a, board, n, stats); stats["moves"] += 1
            else:
                mv, s = mover("base", b, board, n, stats); s = -s if s is not None else None
            if s is not None:      # consecutive plies, so both engines must agree
                hi = hi + 1 if s >= 700 else 0; lo = lo + 1 if s <= -700 else 0
                dr = dr + 1 if abs(s) <= 10 and ply > 60 else 0
            if hi >= 6: res = 1.0; break
            if lo >= 6: res = 0.0; break
            if dr >= 12: res = 0.5; break
            board.push(mv)
        return fen, policy, leader, seed, 0.5 if res is None else res, stats
    finally:
        a.quit(); b.quit()

if __name__ == "__main__":
    pairs, nodes, pols, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3].split(","), sys.argv[4]
    pos = [p for p in json.load(open("positions_levels.json")) if p["eval"] < 250]
    jobs = [(p["fen"], pol, l, 1000003 * i + g, nodes) for g in range(pairs) for i, p in enumerate(pos)
            for pol in pols for l in (True, False)]
    with Pool(4) as pool:
        res = list(pool.imap_unordered(play, jobs, chunksize=1))
    json.dump(res, open(out, "w")); print(len(pos), "positions", len(res), "games")
