"""Generic, type-free search signals per position (leader = white), from one 20k-node search."""
import json, statistics as st, chess, chess.engine
from multiprocessing import Pool
from common import open_engine, cp
V = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 0}
def feat(p):
    e = open_engine(wdl=False)
    try:
        b = chess.Board(p["fen"]); s, m = {}, {}
        with e.analysis(b, chess.engine.Limit(nodes=20000)) as an:
            for i in an:
                if "score" in i and i.get("pv") and "upperbound" not in i and "lowerbound" not in i:
                    s[i["depth"]] = cp(i["score"], True); m[i["depth"]] = i["pv"][0]
        d = sorted(s); late = [s[x] for x in d if x >= 4]; h = len(d) // 2
        return {**p, "depth": d[-1], "eval_err": abs(s[d[0]] - s[d[-1]]), "volatility": st.pstdev(late),
                "drift": s[d[-1]] - s[d[h]], "bm_changes": sum(m[a] != m[c] for a, c in zip(d, d[1:])) / len(d),
                "material": sum(V[x.piece_type] for x in b.piece_map().values())}
    finally: e.quit()
if __name__ == "__main__":
    with Pool(4) as pool: r = pool.map(feat, json.load(open("endgame_positions.json")))
    json.dump(r, open("generic_features.json", "w")); print(len(r))
