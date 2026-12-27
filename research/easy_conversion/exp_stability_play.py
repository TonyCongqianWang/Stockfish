"""Benefit side: the converting side switches to MultiPV only when its previous eval was
>= GATE, then plays the top line or the most stable line within MARGIN. Same node budget."""
import json, random, sys, chess, chess.engine
from multiprocessing import Pool
from common import open_engine, cp
from exp_stability_cost import lines

US, OPP = (2000, 5000), (6000, 12000)
GATE, MARGIN, MAX_PLIES = 250, 30, 200
POLICIES = {"base": (1, "top"), "cmpv2_top": (2, "top"), "cmpv2_stable": (2, "stable"), "cmpv3_stable": (3, "stable")}

def pick(eng, board, nodes, k, rule, gated):
    if k == 1 or not gated:
        r = eng.play(board, chess.engine.Limit(nodes=nodes), info=chess.engine.INFO_SCORE)
        return r.move, (cp(r.info["score"], board.turn) if "score" in r.info else 0), False
    ls = lines(eng, board, nodes, k)
    if rule == "top":
        ch = ls[0]
    else:
        ok = [l for l in ls if l["score"] >= ls[0]["score"] - MARGIN]
        ch = max(ok, key=lambda l: (l["rank1"], -l["vol"], l["score"]))
    return ch["move"], ls[0]["score"], True

def play(args):
    fen, ev0, policy, seed = args
    k, rule = POLICIES[policy]; rng = random.Random(seed)
    a, b = open_engine(wdl=False), open_engine(wdl=False)
    try:
        board = chess.Board(fen); us = board.turn; s = 0; last = ev0
        sw = sl = sd = 0; mpv_moves = our_moves = 0
        for ply in range(MAX_PLIES):
            o = board.outcome(claim_draw=True)
            if o: return fen, policy, (0.5 if o.winner is None else float(o.winner == us)), mpv_moves, our_moves
            if board.turn == us:
                mv, last, used = pick(a, board, rng.randint(*US), k, rule, last >= GATE)
                mpv_moves += used; our_moves += 1
                if mv not in board.legal_moves:
                    mv = a.play(board, chess.engine.Limit(nodes=1000)).move
            else:
                r = b.play(board, chess.engine.Limit(nodes=rng.randint(*OPP)), info=chess.engine.INFO_SCORE)
                s = cp(r.info["score"], us) if "score" in r.info else 0
                sw = sw + 1 if s >= 700 else 0; sl = sl + 1 if s <= -700 else 0
                sd = sd + 1 if abs(s) <= 15 and ply > 60 else 0
                if sw >= 4 or sl >= 4 or sd >= 10:
                    return fen, policy, (1.0 if sw >= 4 else 0.0 if sl >= 4 else 0.5), mpv_moves, our_moves
                mv = r.move
            board.push(mv)
        return fen, policy, (1.0 if s >= 300 else 0.0 if s <= -300 else 0.5), mpv_moves, our_moves
    finally:
        a.quit(); b.quit()

if __name__ == "__main__":
    games = int(sys.argv[1])
    pos = [p for p in json.load(open("positions_levels.json")) if p["eval"] >= 100]
    jobs = [(p["fen"], p["eval"], pol, 1000003 * i + g) for i, p in enumerate(pos) for g in range(games) for pol in POLICIES]
    out = []
    with Pool(4) as pool:
        for x in pool.imap_unordered(play, jobs, chunksize=1):
            out.append(x)
    json.dump(out, open("stability_play.json", "w"))
    print(len(pos), "positions", len(out), "games")
