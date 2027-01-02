"""calib.py BASE.json[,..] NEW.json[,..]: searches run on to 3x the stopping point. How often does the best move still change, by stable iterations at the stop?"""
import sys, json, math, collections
load = lambda a: sum((json.load(open(f)) for f in a.split(",")), [])
A, B = load(sys.argv[1]), load(sys.argv[2])
def rows(R):
    out = {}
    for r in R:
        T = r["T"]
        if r["i"] >= 60 or len(T) < 6: continue
        s = next((j for j, t in enumerate(T) if t[2] > t[4]), None)
        if s is None or s < 4: continue
        out[r["g"], r["i"]] = dict(n=T[s][2], st=T[s][1], inst=T[s][8], move=T[s][11], ch=r["bm"] != T[s][11], ratio=r["n"] / T[s][2])
    return out
a, b = rows(A), rows(B); ks = [k for k in a if k in b]; print(len(ks), "paired searches; continuation x%.2f / x%.2f" % tuple(sum(x[k]["ratio"] for k in ks) / len(ks) for x in (a, b)))
def line(nm, f):
    o = []
    for x in (a, b):
        v = [x[k] for k in ks if f(x[k])]; n = len(v); p = sum(r["ch"] for r in v) / max(1, n); o.append(f"n={n:5d} {100*p:5.1f}% +- {196*(p*(1-p)/max(1,n))**.5:4.1f}")
    print(f"{nm:28s} master {o[0]}   rule {o[1]}")
line("all", lambda r: 1)
for lo, hi in ((0, 2), (2, 5), (5, 8), (8, 11), (11, 14), (14, 18), (18, 99)): line(f"stable for {lo}-{hi-1} iterations", lambda r: lo <= r["st"] < hi)
d = collections.defaultdict(list)
for k in ks: d[k[0]].append(b[k]["ch"] - a[k]["ch"])
n = len(ks); m = sum(map(sum, d.values())) / n; print("difference in changes %+.2f%% +- %.2f" % (100 * m, 196 * (sum((sum(v) - m * len(v)) ** 2 for v in d.values())) ** .5 / n), " nodes at stop %+.1f%%" % (100 * (sum(b[k]["n"] for k in ks) / sum(a[k]["n"] for k in ks) - 1)))
