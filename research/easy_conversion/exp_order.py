"""How much of the search is spent on moves tried before the cutoff move, by reason? argv: nodes n_positions out.json"""
import json, os, sys, numpy as np, chess, chess.engine
from multiprocessing import Pool
from common import open_engine
E = []
C = ("no TT move", "TT move failed", "excluded-move search", "TT move cut")
def run(fen):
    if not E: E.append(open_engine(wdl=False))
    x = E[0].analyse(chess.Board(fen), chess.engine.Limit(nodes=int(sys.argv[1])), game=object())
    v = np.array(list(map(int, x["string"].split()[1:]))).reshape(2, 14); return [int(x["nodes"])] + v.sum(0).tolist()
if __name__ == "__main__":
    O = json.load(open("openings2.json"))[:int(sys.argv[2])]
    with Pool(4) as p: R = np.array(p.map(run, O, chunksize=4), float)
    json.dump(R.tolist(), open(sys.argv[3], "w")); n = R[:, 0]; w, c, t, f = R[:, 1:4], R[:, 4:8], R[:, 8:12], R[:, 12:15]
    print(f"{len(R)} positions, {n.mean():.0f} nodes each; nodes under moves tried before the cutoff: {100*w.sum()/n.sum():.1f}% of all")
    for k in range(3): print(f"  {C[k]:22s} {100*w[:, k].sum()/n.sum():5.1f}% of nodes")
    print("cutoffs by situation: share, average number of moves searched, share of such nodes that never cut")
    for k in range(4): print(f"  {C[k]:22s} {100*c[:, k].sum()/c.sum():5.1f}%  {t[:, k].sum()/c[:, k].sum():.2f}" + (f"  {100*f[:, k].sum()/(f[:, k].sum()+c[:, k].sum()+(c[:, 3].sum() if k == 1 else 0)):.0f}%" if k < 3 else ""))
