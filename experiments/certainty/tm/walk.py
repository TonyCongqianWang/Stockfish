"""walk.py ENGINE GAMES.json FROM TO OUT.json [k=v,...]: search one side of each game along its moves, clock in nodes (1250 per ms), log every TM decision."""
import sys, json, os, subprocess
from concurrent.futures import ThreadPoolExecutor as T
eng, gf, a, b, out = sys.argv[1:6]; env = dict(os.environ, TMP_=sys.argv[6] if len(sys.argv) > 6 else "")
G = json.load(open(gf))[int(a):int(b)]
def work(k):
    p = subprocess.Popen([eng], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env); R = []
    w = lambda x: p.stdin.write(x + "\n")
    w("setoption name nodestime value 1250")
    for gi in range(k, len(G), 4):
        g = G[gi]; w("ucinewgame")
        for i in range(gi // 4 % 2, min(len(g["mv"]), 80), 2):
            black = (g["fen"].split()[1] == "b") ^ (i % 2); me, op = g["ck"][i][i % 2], g["ck"][i][1 - i % 2]; wt, bt = (op, me) if black else (me, op)
            w(f"position fen {g['fen']} moves {' '.join(g['mv'][:i])}"); w(f"go wtime {wt} btime {bt} winc 50 binc 50"); L, n = [], 0
            while True:
                l = p.stdout.readline()
                if l.startswith("T "): L.append([float(x) if "." in x else x if x[0] in "abcdefgh" and len(x) < 6 else int(x) for x in l.split()[1:]])
                elif " nodes " in l: n = int(l.split(" nodes ")[1].split()[0])
                elif l.startswith("bestmove"): break
            R.append(dict(g=int(a) + gi, i=i, T=L, n=n, bm=l.split()[1]))
    w("quit"); return R
with T(4) as t: R = sum(t.map(work, range(4)), [])
json.dump(R, open(out, "w")); print(len(R), "searches")
