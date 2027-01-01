"""time_use.py NEW BASE POS.epd: clock time, nodes and depth per move at 3 s left + 0.05 s, on 5 moves of the same line, paired by position."""
import subprocess, sys, re, math, time
from concurrent.futures import ThreadPoolExecutor as T
NEW, BASE, F = sys.argv[1:4]
fens = [l.strip() for l in open(F) if l.strip()]
class E:
    def __init__(s, p):
        s.p = subprocess.Popen([p], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1); s.w("setoption name Hash value 16"); s.new()
    def w(s, x): s.p.stdin.write(x + "\n"); s.p.stdin.flush()
    def new(s):
        s.w("ucinewgame"); s.w("isready")
        while "readyok" not in s.p.stdout.readline(): pass
    def go(s, fen, mv, lim):
        s.w(f"position fen {fen} moves {' '.join(mv)}"); t = time.perf_counter(); s.w("go " + lim); last = ""
        while True:
            l = s.p.stdout.readline()
            if l.startswith("info depth") and " nodes " in l and "bound" not in l: last = l
            if l.startswith("bestmove"): break
        g = lambda k: int(re.search(rf" {k} (\d+)", last)[1]) if last else 0
        return l.split()[1], time.perf_counter() - t, g("nodes"), g("depth")
def work(k):
    a = {"new": E(NEW), "base": E(BASE)}; out = []
    for i in range(k, len(fens), 3):
        f = fens[i]; a["base"].new(); mv = []
        for _ in range(9):
            m = a["base"].go(f, mv, "nodes 20000")[0]
            if m == "(none)": break
            mv.append(m)
        if len(mv) < 9: continue
        for rep in range(2):
            r = {}
            for e in (("new", "base") if (i // 3 + rep) % 2 else ("base", "new")):
                a[e].new(); x = [a[e].go(f, mv[:j], "wtime 3000 btime 3000 winc 50 binc 50")[1:] for j in range(0, 10, 2)]
                r[e] = [sum(y[c] for y in x) for c in range(3)]
            n, b = r["new"], r["base"]
            out.append((i, math.log(n[0] / b[0]), math.log(n[1] / b[1]), math.log(n[1] / n[0] * b[0] / b[1]), (n[2] - b[2]) / 5))
    return out
with T(3) as t: R = sum(t.map(work, range(3)), [])
by = {}
for r in R: by.setdefault(r[0], []).append(r[1:])
for c, nm in enumerate(["time %", "nodes %", "nodes/s %", "depth"]):
    x = [sum(v[c] for v in vs) / len(vs) * (100 if c < 3 else 1) for vs in by.values()]; m = sum(x) / len(x)
    print(f"{nm:10s} {m:+.2f} +- {1.96*(sum((y-m)**2 for y in x)/(len(x)-1)/len(x))**.5:.2f}   ({len(x)} positions)")
