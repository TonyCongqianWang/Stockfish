"""Cost of (conditional) MultiPV + stability-based choice, measured as move-quality loss
against a strong reference (child searched at REF nodes), in cp and in expected score (WDL)."""
import json, statistics, sys, chess, chess.engine
from multiprocessing import Pool
from common import open_engine, cp

BUDGETS = [2000, 10000, 50000]
REF = 1_000_000
MARGIN = 30

def lines(eng, board, nodes, k):
    hist, top = {}, {}
    with eng.analysis(board, chess.engine.Limit(nodes=nodes), multipv=k) as an:
        for info in an:
            if "pv" in info and "score" in info and info["pv"] and "depth" in info:
                if "upperbound" in info or "lowerbound" in info: continue
                mv = info["pv"][0]; d = info["depth"]
                hist.setdefault(mv, []).append((d, cp(info["score"], board.turn)))
                if info.get("multipv", 1) == 1: top[d] = mv
        bm = an.wait().move
    # last multipv set: the moves reported at the final depth
    maxd = max(top) if top else 0
    out = []
    for mv, h in hist.items():
        if h[-1][0] < maxd - 1: continue                       # not a current line
        ds = [d for d in top if d >= 4] or list(top)
        out.append({"move": mv, "score": h[-1][1],
                    "rank1": sum(top[d] == mv for d in ds) / max(len(ds), 1),
                    "vol": statistics.pstdev([s for d, s in h if d >= 4] or [h[-1][1]])})
    out.sort(key=lambda l: -l["score"])
    return out[:k] or [{"move": bm, "score": 0, "rank1": 1, "vol": 0}]

def choose(eng, board, nodes, k, rule):
    if k == 1:
        return eng.play(board, chess.engine.Limit(nodes=nodes)).move
    ls = lines(eng, board, nodes, k)
    if rule == "top":
        return ls[0]["move"]
    ok = [l for l in ls if l["score"] >= ls[0]["score"] - MARGIN]
    return max(ok, key=lambda l: (l["rank1"], -l["vol"], l["score"]))["move"]

POLICIES = [("mpv1", 1, "top"), ("mpv2", 2, "top"), ("mpv3", 3, "top"), ("mpv2_stable", 2, "stable"), ("mpv3_stable", 3, "stable")]

def job(p):
    eng = open_engine(hash_mb=32); board = chess.Board(p["fen"]); us = board.turn
    try:
        picks = {}
        for n in BUDGETS:
            for name, k, rule in POLICIES:
                eng.configure({"Clear Hash": None})
                picks[f"{name}@{n}"] = choose(eng, board, n, k, rule).uci()
        eng.configure({"Clear Hash": None})
        refbest = eng.play(board, chess.engine.Limit(nodes=REF)).move.uci()
        refv = {}
        for mv in set(picks.values()) | {refbest}:
            b = board.copy(); b.push_uci(mv)
            if b.is_game_over():
                o = b.outcome(); refv[mv] = (3000 if o.winner == us else 0, 1.0 if o.winner == us else 0.5); continue
            eng.configure({"Clear Hash": None})
            i = eng.analyse(b, chess.engine.Limit(nodes=REF))
            refv[mv] = (cp(i["score"], us), i["wdl"].pov(us).expectation())
        return {**p, "picks": picks, "refbest": refbest, "refv": refv}
    finally:
        eng.quit()

if __name__ == "__main__":
    pos = json.load(open("positions_levels.json"))
    with Pool(4) as pool:
        res = pool.map(job, pos, chunksize=1)
    json.dump(res, open("stability_cost.json", "w"))
    print(len(res), "positions")
