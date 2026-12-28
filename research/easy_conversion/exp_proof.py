"""Test 2: does the cost of proving 'at least +3.5' (root as a cut node) predict conversion? argv: positions.json out.json max_nodes
Leader is put on move. For targets +2.5/+3.5: nodes and depth of a null-window root search until it holds at depth >= 10."""
import json, math, sys, chess, chess.engine
from multiprocessing import Pool
from common import open_engine, cp
E = {}; V = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 0}
def internal(c, b):
    m = min(max(sum(V[p.piece_type] for p in b.piece_map().values()), 17), 78) / 58
    return round(c * (((-142.72052667*m + 372.35176398)*m - 340.71073572)*m + 415.23490212) / 100)
def run(a):
    i, fen, s, N = a; b = chess.Board(fen); lead = s > 0
    for k in ("n", "p"):
        if k not in E: E[k] = open_engine(wdl=False)
    if b.turn != lead: b.push(E["n"].play(b, chess.engine.Limit(nodes=60000), game=object()).move)
    if b.is_game_over(): return i, None
    x = E["n"].analyse(b, chess.engine.Limit(nodes=60000), game=object()); r = {"normal": max(-1500, min(1500, cp(x["score"], lead))), "ndepth": x["depth"]}
    w = list(map(int, x["string"].split()[1:])); r["nwaste"] = sum(w[0:3]) / max(1, x["nodes"]); r["nrank"] = sum(w[7:10]) / max(1, sum(w[3:6]))
    for t in (250, 350):
        E["p"].configure({"ProofBeta": internal(t, b)}); need = None; g = object()
        with E["p"].analysis(b, chess.engine.Limit(nodes=N), game=g) as an:
            for inf in an:
                if "score" in inf and "nodes" in inf and "depth" in inf:
                    ok = bool(inf.get("lowerbound"))   # "upperbound" lines mean the target was NOT reached
                    if ok and inf["depth"] >= 10: need = inf["nodes"]; break
                    r[f"d{t}"] = inf["depth"]
        r[f"proof{t}"] = math.log10(need) if need else math.log10(N) + .5; r[f"ok{t}"] = int(need is not None)
    r["material"] = sum(V[p.piece_type] for p in b.piece_map().values()); r["pawns"] = len(b.pieces(1, True)) + len(b.pieces(1, False)); return i, r
if __name__ == "__main__":
    P = json.load(open(sys.argv[1])); N = int(sys.argv[3])
    with Pool(4) as p: R = dict(p.imap_unordered(run, [(i, f, s, N) for i, (f, s) in enumerate(P)]))
    json.dump([R[i] for i in range(len(P))], open(sys.argv[2], "w")); ok = [r for r in R.values() if r]
    for t in (250, 350): print(t, "proved %.2f" % (sum(r[f"ok{t}"] for r in ok) / len(ok)), "log10 nodes quartiles", [round(sorted(r[f"proof{t}"] for r in ok)[int(q * len(ok))], 2) for q in (.1, .25, .5, .75, .9)])
