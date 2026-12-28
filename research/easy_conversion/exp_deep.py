"""Is unexplained 'conversion difficulty' just eval error? Adds deep-search scores to the test-2 baseline. argv: nodes out.json; then analyse_deep.py"""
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
