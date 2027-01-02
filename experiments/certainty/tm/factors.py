"""factors.py BASE.json NEW.json: which time management factor differs at the stopping point, paired by position, error bars by game."""
import sys, json, math, collections
A, B = (json.load(open(f)) for f in sys.argv[1:3]); hi = int(sys.argv[3]) if len(sys.argv) > 3 else 60
key = lambda r: (r["g"], r["i"]); A = {key(r): r for r in A}; B = {key(r): r for r in B}
names = ["nodes used", "fallingEval", "reduction", "instability", "effort factor", "product", "iterations", "stable iterations", "repeats (share of nodes used)"]
def feat(r):
    t = r["T"][-1]
    return [math.log(max(1, r["n"])), math.log(t[5]), math.log(t[7]), math.log(t[8]), math.log(t[9]), math.log(t[5] * t[7] * t[8] * t[9]), t[0], t[1], 0]
D = [collections.defaultdict(list) for _ in names]
for k in A:
    if k in B and k[1] < hi and A[k]["T"] and B[k]["T"] and len(A[k]["T"]) > 3 and len(B[k]["T"]) > 3:
        x, y = feat(A[k]), feat(B[k])
        for j in range(8): D[j][k[0]].append((y[j] - x[j]) * (100 if j < 6 else 1))
for j in range(8):
    n = sum(map(len, D[j].values())); m = sum(map(sum, D[j].values())) / n; G = len(D[j])
    s = (sum((sum(v) - m * len(v)) ** 2 for v in D[j].values()) * G / (G - 1)) ** .5 / n
    print(f"{names[j]:20s} {m:+.2f}{'%' if j < 6 else ' '} +- {1.96*s:.2f}")
tot = [sum(r["n"] for k, r in X.items() if k[1] < hi) / 1e6 for X in (A, B)]; print("total nodes %.1fM vs %.1fM (%+.1f%%)" % (*tot, 100 * (tot[1] / tot[0] - 1)), n, "searches")
