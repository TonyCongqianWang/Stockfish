"""Log refuted decisions (build with log_refutations.patch). argv: engine outdir positions.json count nodes"""
import json, os, random, sys, chess, chess.engine
from multiprocessing import Pool
E, OUT, PF, N, NODES = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
def run(a):
    i, p = a; e = chess.engine.SimpleEngine.popen_uci(E, env={**os.environ, "RF_LOG": f"{OUT}/{i}.bin"}); e.configure({"Hash": 64})
    e.play(chess.Board(p["fen"]), chess.engine.Limit(nodes=NODES)); e.quit()
if __name__ == "__main__":
    P = json.load(open(PF)); idx = list(range(len(P))); random.Random(3).shuffle(idx)
    with Pool(4) as pool: pool.map(run, [(i, P[i]) for i in idx[:N]], chunksize=1)
