"""Phase 2: the converting side follows a move-selection policy at *every* move.
All policy signals are free by-products of its own MultiPV-3 search (same node budget)."""
import json, random, statistics, sys, chess, chess.engine
from multiprocessing import Pool
from common import open_engine, cp

US, OPP = (1000, 2500), (3000, 6000)
MAX_PLIES, GATE, MARGIN, K = 200, 150, 40, 3
PIECE = {chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
npm = lambda b: sum(PIECE.get(p.piece_type, 0) for p in b.piece_map().values())

def lines(eng, board, nodes, k):
    hist = {}
    with eng.analysis(board, chess.engine.Limit(nodes=nodes), multipv=k) as an:
        for info in an:
            if "pv" in info and "score" in info and info["pv"]:
                h = hist.setdefault(info.get("multipv", 1), [])
                h.append((info.get("depth", 0), cp(info["score"], board.turn), info["pv"]))
        bm = an.wait().move
    out = []
    for i, h in sorted(hist.items()):
        d, s, pv = h[-1]
        seq = [x[1] for x in h if x[0] >= 4] or [s]
        out.append({"move": pv[0], "score": s, "pv": pv, "vol": statistics.pstdev(seq)})
    return out, bm

def choose(policy, eng, board, nodes):
    if policy == "base" or policy.startswith("cs"):
        return eng.play(board, chess.engine.Limit(nodes=nodes)).move
    ls, bm = lines(eng, board, nodes, K)
    if not ls: return bm
    ls = [l for l in ls if l["move"] in board.legal_moves] or ls
    best = max(l["score"] for l in ls)
    if policy == "mpv" or best < GATE:
        return max(ls, key=lambda l: l["score"])["move"]
    ok = [l for l in ls if l["score"] >= best - MARGIN and l["score"] >= GATE - 30]
    def forcing(l):
        b = board.copy(); b.push(l["move"])
        return sum(1 for x in b.legal_moves if b.gives_check(x) or b.is_capture(x))
    def simp(l):
        b = board.copy()
        for x in l["pv"][:8]:
            if x not in b.legal_moves: break
            b.push(x)
        return npm(b)
    key = {"forcing": forcing, "vol": lambda l: l["vol"], "simplify": simp}[policy]
    return min(ok, key=lambda l: (key(l), -l["score"]))["move"]

def play(args):
    fen, policy, seed, us_n, opp_n = args
    global US, OPP
    US, OPP = us_n, opp_n
    rng = random.Random(seed)
    a, b = open_engine(wdl=False), open_engine(wdl=False)
    if policy.startswith("cs"):
        a.configure({"ConvertSimplify": int(policy[2:])})
    try:
        board = chess.Board(fen); us = board.turn; s = 0
        sw = sl = sd = 0
        for ply in range(MAX_PLIES):
            o = board.outcome(claim_draw=True)
            if o: return fen, policy, (0.5 if o.winner is None else float(o.winner == us))
            if board.turn == us:
                mv = choose(policy, a, board, rng.randint(*US))
            else:
                r = b.play(board, chess.engine.Limit(nodes=rng.randint(*OPP)), info=chess.engine.INFO_SCORE)
                s = cp(r.info["score"], us) if "score" in r.info else 0
                sw = sw + 1 if s >= 700 else 0; sl = sl + 1 if s <= -700 else 0
                sd = sd + 1 if abs(s) <= 15 and ply > 60 else 0
                if sw >= 4: return fen, policy, 1.0
                if sl >= 4: return fen, policy, 0.0
                if sd >= 10: return fen, policy, 0.5
                mv = r.move
            board.push(mv)
        return fen, policy, (1.0 if s >= 300 else 0.0 if s <= -300 else 0.5)
    finally:
        a.quit(); b.quit()

if __name__ == "__main__":
    games = int(sys.argv[1])
    pols = sys.argv[2].split(",") if len(sys.argv) > 2 else ["base", "mpv", "forcing", "vol", "simplify"]
    tag = sys.argv[3] if len(sys.argv) > 3 else ""
    if tag == "strong":
        US = OPP = (8000, 16000)
    pos = [r["fen"] for r in json.load(open("metrics.json")) if r["best_eval"] >= 120]
    jobs = [(f, p, hash((f, g)) & 0xffffffff, US, OPP) for f in pos for g in range(games) for p in pols]
    out = []
    with Pool(4) as pool:
        for x in pool.imap_unordered(play, jobs, chunksize=1):
            out.append(x)
    json.dump(out, open(f"policy_results{('_' + tag) if tag else ''}.json", "w"))
    print(len(pos), "positions", len(out), "games")
