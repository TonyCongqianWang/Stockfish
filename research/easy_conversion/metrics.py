"""For each position: candidate moves (within DELTA of best and still winning), and
several 'sharpness / difficulty' metrics for each candidate."""
import json, math, statistics, sys, chess, chess.engine
from multiprocessing import Pool
from common import open_engine, cp

DELTA, WIN_MIN = 60, 120
REF = chess.engine.Limit(nodes=400000)
SUB = chess.engine.Limit(nodes=60000)
TAU = 60.0
PIECE = {chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}

def npm(b):
    return sum(PIECE.get(p.piece_type, 0) for p in b.piece_map().values())

def exp_score(info, us):
    return info["wdl"].pov(us).expectation()

def metrics_for(eng, board, mv, us):
    m = {}
    b1 = board.copy(); b1.push(mv)
    # --- volatility of the candidate's eval across depths (opponent to move)
    scores = []
    with eng.analysis(b1, chess.engine.Limit(depth=16)) as an:
        for info in an:
            if "score" in info and "depth" in info and info.get("multipv", 1) == 1 and "upperbound" not in info and "lowerbound" not in info:
                scores.append((info["depth"], cp(info["score"], us)))
    by_d = {}
    for d, s in scores: by_d[d] = s
    seq = [by_d[d] for d in sorted(by_d) if d >= 5]
    m["volatility"] = statistics.pstdev(seq) if len(seq) > 1 else 0.0
    m["shallow_swing"] = abs(by_d.get(4, seq[0] if seq else 0) - (seq[-1] if seq else 0))
    # --- opponent side: forcing moves and number of good replies
    m["opp_forcing"] = sum(1 for x in b1.legal_moves if b1.gives_check(x) or b1.is_capture(x))
    if b1.is_game_over():
        return None
    infos = eng.analyse(b1, SUB, multipv=6)
    ob = cp(infos[0]["score"], b1.turn)
    m["opp_breadth"] = sum(1 for i in infos if ob - cp(i["score"], b1.turn) <= 50)
    pv = infos[0].get("pv", [])
    # material at end of PV (simplification)
    bpv = b1.copy()
    for x in pv[:10]:
        bpv.push(x)
    m["material"] = npm(bpv)
    if not pv:
        return m
    # --- our next decision point: breadth + soft expected score
    b2 = b1.copy(); b2.push(pv[0])
    if b2.is_game_over():
        m.update(breadth=1, soft=1.0, gap=0); return m
    infos2 = eng.analyse(b2, SUB, multipv=8)
    vals = [cp(i["score"], us) for i in infos2]
    es = [exp_score(i, us) for i in infos2]
    best = vals[0]
    m["breadth"] = sum(1 for v in vals if best - v <= 50)
    w = [math.exp((v - best) / TAU) for v in vals]
    m["soft"] = sum(wi * e for wi, e in zip(w, es)) / sum(w)
    # --- only-move density: gap best vs 2nd at our next 3 decision points along PV
    gap, bb = 0, b2.copy()
    line = infos2[0].get("pv", [])
    for k in range(3):
        if bb.is_game_over(): break
        ii = eng.analyse(bb, chess.engine.Limit(nodes=30000), multipv=2)
        if len(ii) >= 2:
            gap += min(300, cp(ii[0]["score"], us) - cp(ii[1]["score"], us))
        pl = ii[0].get("pv", [])
        if len(pl) < 2: break
        bb.push(pl[0]); bb.push(pl[1])
    m["gap"] = gap
    return m

def analyse_pos(p):
    eng = open_engine(hash_mb=64)
    try:
        board = chess.Board(p["fen"]); us = board.turn
        infos = eng.analyse(board, REF, multipv=6)
        best = cp(infos[0]["score"], us)
        cands = []
        for i in infos:
            s = cp(i["score"], us)
            if best - s <= DELTA and s >= WIN_MIN:
                eng.configure({"Clear Hash": None})
                mt = metrics_for(eng, board, i["pv"][0], us)
                if mt is None: continue
                cands.append({"move": i["pv"][0].uci(), "eval": s,
                              "wdl": exp_score(i, us), **mt})
        return {**p, "best_eval": best, "cands": cands}
    finally:
        eng.quit()

if __name__ == "__main__":
    pos = json.load(open("positions.json"))
    with Pool(4) as pool:
        res = pool.map(analyse_pos, pos)
    json.dump(res, open("metrics.json", "w"), indent=1)
    multi = [r for r in res if len(r["cands"]) >= 2]
    print(len(res), "positions,", len(multi), "with >=2 candidates,",
          sum(len(r["cands"]) for r in multi), "candidates")
