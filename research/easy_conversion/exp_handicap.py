"""Does the score of a handicapped search (leader only gets its first few moves per node) predict conversion beyond the eval?
argv: nodes n_positions out.json. Outcomes come from games already played (convert*.json)."""
import json, os, sys, time, numpy as np, chess, chess.engine
from multiprocessing import Pool
from common import open_engine, cp
CFG = {"normal": {}, "h3": {"HcMoves": 3}, "h2": {"HcMoves": 2}, "h1": {"HcMoves": 1}, "h2d": {"HcMoves": 2, "HcDef": 1500}}
if "CFG" in os.environ: CFG = {"normal": {}, **json.loads(os.environ["CFG"])}   # other handicaps, name -> options
E = {}
V = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 0}
def run(a):
    i, fen, s, n = a; b = chess.Board(fen); lead = s > 0; r = {}
    if b.turn != lead:                       # leader to move: needed because the handicap follows the root side
        if "normal" not in E: E["normal"] = open_engine(wdl=False)
        b.push(E["normal"].play(b, chess.engine.Limit(nodes=n), game=object()).move)
        if b.is_game_over(): return i, None
    for k, o in CFG.items():
        if k not in E: E[k] = open_engine(wdl=False)
        if o and k not in E.get("_set", set()): E[k].configure(o); E.setdefault("_set", set()).add(k)
        r[k] = max(-1500, min(1500, cp(E[k].analyse(b, chess.engine.Limit(nodes=n), game=object())["score"], lead)))
    r["material"] = sum(V[p.piece_type] for p in b.piece_map().values()); r["pawns"] = len(b.pieces(1, True)) + len(b.pieces(1, False))
    return i, r
if __name__ == "__main__":
    n, m = int(sys.argv[1]), int(sys.argv[2]); P, Y = [], []
    for h in "ab":
        p = json.load(open(f"convert2_pos_{h}.json")); g = [json.load(open(f"convert{k}_{h}.json")) for k in (2, 3)]
        y = np.mean([g[0]["base"], g[0]["ConvertSimplify=1"], *[g[1][v] for v in g[1] if v != "base"]], axis=0); P += p; Y += list(y)
    P, Y = P[:m], Y[:m]; t = time.time()
    with Pool(4) as pool: R = dict(pool.imap_unordered(run, [(i, f, s, n) for i, (f, s) in enumerate(P)]))
    json.dump([dict(R[i], y=Y[i], i=i) for i in range(len(P)) if R[i]], open(sys.argv[3], "w")); print(len(P), "positions", round(time.time() - t), "s")
