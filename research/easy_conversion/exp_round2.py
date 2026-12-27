"""Round 2: (A) stability preference from the single-PV iteration history, with or without
a cheap verification search of the stable move; (B) in-search TrapPenalty (engine option).
Same playout setup as exp_stability_play.py."""
import json, random, sys, chess, chess.engine
from multiprocessing import Pool
from common import open_engine, cp

US, OPP = (2000, 5000), (6000, 12000)
GATE, MARGIN, MAX_PLIES = 250, 30, 200
POLICIES = ["base", "stab_trust", "stab_verify", "trap8", "trap20"]

def single_pv_history(eng, board, nodes):
    top, last_exact, final = {}, {}, None
    with eng.analysis(board, chess.engine.Limit(nodes=nodes)) as an:
        for info in an:
            if "pv" in info and info["pv"] and "score" in info and "depth" in info \
               and "upperbound" not in info and "lowerbound" not in info:
                mv, s = info["pv"][0], cp(info["score"], board.turn)
                top[info["depth"]] = mv; last_exact[mv] = s; final = (mv, s)
        bm = an.wait().move
    if final is None or final[0] != bm:
        final = (bm, last_exact.get(bm, 0))
    ds = [d for d in top if d >= 4] or list(top)
    cnt = {}
    for d in sorted(ds):
        cnt[top[d]] = cnt.get(top[d], 0) + 1
    stable = max(cnt, key=lambda m: (cnt[m], max(d for d in ds if top[d] == m))) if cnt else bm
    return final, stable, last_exact

def choose(policy, eng, board, nodes, stats):
    if policy in ("base", "trap8", "trap20") or "=" in policy:
        return eng.play(board, chess.engine.Limit(nodes=nodes)).move
    main = int(nodes * (0.85 if policy == "stab_verify" else 1.0))
    (best, bscore), stable, last = single_pv_history(eng, board, main)
    if stable == best or bscore < GATE or stable not in board.legal_moves:
        return best
    stats["trig"] += 1
    if policy == "stab_trust":
        ok = last.get(stable, -10**6) >= bscore - MARGIN
    else:
        i = eng.analyse(board, chess.engine.Limit(nodes=nodes - main), root_moves=[stable])
        ok = cp(i["score"], board.turn) >= bscore - MARGIN
    if ok:
        stats["switch"] += 1
        return stable
    return best

def play(args):
    fen, policy, seed = args
    rng = random.Random(seed); a, b = open_engine(wdl=False), open_engine(wdl=False)
    if policy.startswith("trap"):
        a.configure({"TrapPenalty": int(policy[4:])})
    if "=" in policy:   # e.g. "RiskAversion=100+PlayerNoise=50"
        a.configure({k: int(v) for k, v in (x.split("=") for x in policy.split("+"))})
    stats = {"trig": 0, "switch": 0, "moves": 0}
    try:
        board = chess.Board(fen); us = board.turn; s = 0; sw = sl = sd = 0
        for ply in range(MAX_PLIES):
            o = board.outcome(claim_draw=True)
            if o: return fen, policy, (0.5 if o.winner is None else float(o.winner == us)), stats
            if board.turn == us:
                mv = choose(policy, a, board, rng.randint(*US), stats); stats["moves"] += 1
            else:
                r = b.play(board, chess.engine.Limit(nodes=rng.randint(*OPP)), info=chess.engine.INFO_SCORE)
                s = cp(r.info["score"], us) if "score" in r.info else 0
                sw = sw + 1 if s >= 700 else 0; sl = sl + 1 if s <= -700 else 0
                sd = sd + 1 if abs(s) <= 15 and ply > 60 else 0
                if sw >= 4 or sl >= 4 or sd >= 10:
                    return fen, policy, (1.0 if sw >= 4 else 0.0 if sl >= 4 else 0.5), stats
                mv = r.move
            board.push(mv)
        return fen, policy, (1.0 if s >= 300 else 0.0 if s <= -300 else 0.5), stats
    finally:
        a.quit(); b.quit()

if __name__ == "__main__":
    games = int(sys.argv[1]); tag = sys.argv[2] if len(sys.argv) > 2 else "pressure"
    if tag == "strong":
        US = OPP = (20000, 40000)
    pols = sys.argv[3].split(",") if len(sys.argv) > 3 else POLICIES
    pos = [p for p in json.load(open("positions_levels.json")) if p["eval"] >= 100]
    jobs = [(p["fen"], pol, 1000003 * i + g) for i, p in enumerate(pos) for g in range(games) for pol in pols]
    def init(u, o):
        global US, OPP; US, OPP = u, o
    with Pool(4, initializer=init, initargs=(US, OPP)) as pool:
        out = list(pool.imap_unordered(play, jobs, chunksize=1))
    json.dump(out, open(f"round{sys.argv[4] if len(sys.argv) > 4 else 2}_{tag}.json", "w"))
    print(tag, len(pos), "positions", len(out), "games")
