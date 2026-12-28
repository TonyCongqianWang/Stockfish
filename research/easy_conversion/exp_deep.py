"""Is unexplained 'conversion difficulty' just eval error? Adds deep-search scores to the test-2 baseline. argv: nodes out.json"""
import json, sys, numpy as np, chess, chess.engine
from multiprocessing import Pool
from common import open_engine, cp
E = []
def run(a):
    i, f, s = a
    if not E: E.append(open_engine(hash_mb=64))
    x = E[0].analyse(chess.Board(f), chess.engine.Limit(nodes=int(sys.argv[1])), game=object()); w = x["wdl"].pov(s > 0)
    return i, [max(-1500, min(1500, cp(x["score"], s > 0))), w.expectation()]
if __name__ == "__main__":
    P = json.load(open("good_positions.json"))
    with Pool(4) as p: R = dict(p.imap_unordered(run, [(i, f, s) for i, (f, s) in enumerate(P)]))
    json.dump([R[i] for i in range(len(P))], open(sys.argv[2], "w"))
    sys.argv = ["x", "good_positions.json", "good_proof.json", "good_games_5k.json"]
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()): exec(open("analyse_proof.py").read(), globals())
    X = np.array([R[i] for i in k], float); r = np.corrcoef(a, b)[0, 1]; print("ceiling for R2 of a 2-game mean, from the correlation between games: %.2f" % (2 * r / (1 + r)))
    for lin in (False, True):
        e0 = (y - cv(B, lin))**2; e = (y - cv(np.c_[B, X], lin))**2
        print(("linear" if lin else "boosted trees"), "R2 baseline %.3f, with deep eval %.3f, gain [%+.3f, %+.3f]" % (R_(e0) if False else 1 - e0.sum() / ((y - y.mean())**2).sum(), 1 - e.sum() / ((y - y.mean())**2).sum(), *np.percentile([(e0[i].sum() - e[i].sum()) / ((y[i] - y[i].mean())**2).sum() for i in bs], [2.5, 97.5])))
