"""judge.py ENGINE GAMES.json NODES OUT.json LOG.json...: value of every move that any logged search preferred after 25% of its stopping time, by a deep
search of the position after it. Only positions with two or more such moves."""
import sys, json, subprocess, time
from concurrent.futures import ThreadPoolExecutor as T
eng, gf, nodes, out = sys.argv[1:5]; G = json.load(open(gf)); C = {}
for f in sys.argv[5:]:
    for r in json.load(open(f)):
        t = r["T"]
        if r["i"] >= 60 or not t: continue
        stop = next((x[2] for x in t if x[2] > x[4]), t[-1][2]); s = C.setdefault((r["g"], r["i"]), set()); s.add(r["bm"])
        s.update(x[11] for x in t if x[2] >= .25 * stop)
K = sorted(k for k in C if len(C[k]) > 1); print(len(C), "positions", len(K), "with a choice", sum(len(C[k]) for k in K), "moves", flush=True)
def work(j):
    p = subprocess.Popen([eng], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1); w = lambda x: p.stdin.write(x + "\n"); w("setoption name Hash value 64"); R = []
    for k in K[j::4]:
        g = G[k[0]]; v = {}
        for m in sorted(C[k]):
            w("ucinewgame"); w(f"position fen {g['fen']} moves {' '.join(g['mv'][:k[1]] + [m])}"); w("go nodes " + nodes); s = None
            while True:
                l = p.stdout.readline()
                if " score " in l and "bound" not in l:
                    x = l.split(" score ")[1].split(); s = int(x[1]) if x[0] == "cp" else (3000 if int(x[1]) > 0 else -3000)
                if l.startswith("bestmove"): break
            if s is not None: v[m] = -s
        R.append([k[0], k[1], v])
    w("quit"); return R
t0 = time.time()
with T(4) as t: R = sum(t.map(work, range(4)), [])
json.dump(R, open(out, "w")); print("done %.0fs" % (time.time() - t0))
