"""Per-root-move trap counts from an instrumented build (see instrument_rootmove_traps.patch).
Usage: python3 trap_rootmoves.py <instrumented stockfish binary>"""
import json, subprocess, sys
from multiprocessing import Pool

ENGINE = sys.argv[1] if len(sys.argv) > 1 else None

def run(args):
    fen, nodes = args
    p = subprocess.Popen([ENGINE], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    p.stdin.write(f"setoption name Hash value 64\nsetoption name MultiPV value 6\n"
                  f"position fen {fen}\ngo nodes {nodes}\n")
    p.stdin.flush()
    res = {}
    for line in p.stdout:
        if line.startswith("info string traps"):
            t = line.split()
            res[t[3]] = dict(zip(t[4::2], map(int, t[5::2])))
        if line.startswith("bestmove"):
            break
    p.stdin.write("quit\n"); p.stdin.flush(); p.wait()
    return fen, nodes, res

if __name__ == "__main__":
    pos = [r for r in json.load(open("metrics.json")) if len(r["cands"]) >= 2]
    jobs = [(r["fen"], n) for r in pos for n in (1_000_000, 3_000_000)]
    with Pool(4) as pool:
        out = pool.map(run, jobs)
    data = {}
    for fen, n, res in out:
        data.setdefault(fen, {})[str(n)] = res
    json.dump(data, open("trap_rootmoves.json", "w"))
    print(len(data), "positions")
