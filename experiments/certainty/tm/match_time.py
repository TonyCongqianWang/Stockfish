"""match_time.py BASE.json[,..] NEW.json[,..]: simulate move times of the rule with other constants on logged 3x searches, paired with master's own.
The rule's clock runs 2.5% faster per node (its speed loss). previousTimeReduction is carried along the game as in the engine."""
import sys, json, math, collections
SPEED = .975
def load(a):
    G = collections.defaultdict(list)
    for f in a.split(","):
        for r in json.load(open(f)):
            if r["i"] < 60: G[r["g"]].append(r)
    for g in G.values(): g.sort(key=lambda r: r["i"])
    return G
clamp = lambda x, a, b: a if x < a else b if x > b else x
P0 = dict(s0=4.96, s1=18.79, ib=1.077, ic=2.229, e0=75800, e1=104510, k=1.0, c=1.468)
def sim(G, speed=1.0, **p):
    q = dict(P0, **p); s0, s1, ib, ic, e0, e1, k, c = (q[x] for x in ("s0", "s1", "ib", "ic", "e0", "e1", "k", "c")); out = {}
    for g, rs in G.items():
        prev = .85
        for r in rs:
            last = None
            for t in r["T"]:
                tr = clamp(.639 + (t[1] - s0) * 1.073 / (s1 - s0), .629, 1.544); red = (c + prev) / (2.284 * tr)
                ins = ib + (t[8] - 1.077) * ic / 2.229; eff = clamp(.969 - (t[10] - e0) * .255 / (e1 - e0), .693, .838)
                el = t[2] / speed; f = t[5] * red * ins * eff * k; last = (el / t[3], t[5], red, ins, eff, t[1], t[0])
                if el > t[3] * f: break
            if last: out[g, r["i"]] = last; prev = tr
    return out
def paired(A, B, sel=lambda k, a: True, j=0):
    d = collections.defaultdict(list)
    for k, a in A.items():
        b = B.get(k)
        if b and sel(k, a) and a[0] > 0 and b[0] > 0: d[k[0]].append(math.log(b[j] / a[j]) if j < 5 else b[j] - a[j])
    n = sum(map(len, d.values())); m = sum(map(sum, d.values())) / n; s = sum((sum(v) - m * len(v)) ** 2 for v in d.values()) ** .5 / n
    return m, 1.96 * s, n
def quant(A, qs=(.1, .25, .5, .75, .9)):
    x = sorted(v[0] for v in A.values()); return [x[int(q * len(x))] for q in qs]
def report(A, B):
    for j, nm in enumerate(("time/optimum", "falling eval", "stability", "best move changes", "effort")): m, s, n = paired(A, B, j=j); print(f"  {nm:20s} {100*m:+.2f}% +- {100*s:.2f}")
    for lo, hi in ((0, 10), (10, 20), (20, 30)): m, s, n = paired(A, B, lambda k, a: lo <= k[1] // 2 < hi); print(f"  moves {lo:2d}-{hi:2d} time    {100*m:+.2f}% +- {100*s:.2f}  (n={n})")
    for (lo, hi) in ((0, 5), (5, 11), (11, 15), (15, 99)): m, s, n = paired(A, B, lambda k, a: lo <= (k[1] * 7 + k[0]) % 1 + a[5] < hi); print(f"  master stable {lo}-{hi-1}: {100*m:+.1f}% (n={n})", end=";")
    print("\n  total time %+.2f%%" % (100 * (sum(v[0] for v in B.values()) / sum(v[0] for v in A.values()) - 1)), " quantiles new/master", ["%.3f" % (b / a) for a, b in zip(quant(A), quant(B))])
if __name__ == "__main__":
    A, B = load(sys.argv[1]), load(sys.argv[2]); a = sim(A)
    print("master's constants"); report(a, sim(B, SPEED)); print("flat 1.05 (v2)"); report(a, sim(B, SPEED, k=1.05))
