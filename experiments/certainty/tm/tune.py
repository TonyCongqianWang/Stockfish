"""tune.py JUDGED.json BASE.json[,..] NEW.json[,..]: replay the stopping rule on the logged 3x searches with other constants and score the chosen moves by the
deep judge. Loss = drop in expected score against the best candidate, in 1/1000 of a game point per move. Error bars by game."""
import sys, json, math, collections
J = {(a, b): v for a, b, v in json.load(open(sys.argv[1]))}
load = lambda a: {(r["g"], r["i"]): r for f in a.split(",") for r in json.load(open(f)) if r["i"] < 60 and len(r["T"]) > 5}
A, B = load(sys.argv[2]), load(sys.argv[3]); K = sorted(k for k in A if k in B)
wp = lambda s: 1 / (1 + math.exp(-s / 120))
def loss(k, m):
    v = J.get(k)
    if not v or m not in v: return 0.
    return 1000 * (wp(max(v.values())) - wp(v[m]))
clamp = lambda x, a, b: max(a, min(b, x))
def stop(r, s0=4.96, s1=18.79, ci=2.229, k=1.0, e1=.714):
    prev = None; T = r["T"]
    for t in T:
        red = clamp(.639 + (t[1] - s0) * (1.712 - .639) / (s1 - s0), .629, 1.544); tot = t[7] * t[6] / red  # t[7]*t[6] = (1.468+prev)/2.284
        ins = 1.077 + (t[8] - 1.077) * ci / 2.229
        if t[2] > t[3] * t[5] * tot * ins * t[9] * k: return t
    return None
def evalp(R, **p):
    L, N = {}, {}
    for q in K:
        t = stop(R[q], **p); L[q] = loss(q, t[11] if t else R[q]["bm"]); N[q] = t[2] if t else R[q]["n"]
    return L, N
def cmp(nm, X, Y):
    d = collections.defaultdict(list)
    for q in K: d[q[0]].append(Y[0][q] - X[0][q])
    n = len(K); m = sum(map(sum, d.values())) / n; s = sum((sum(v) - m * len(v)) ** 2 for v in d.values()) ** .5 / n
    print(f"{nm:44s} loss {sum(Y[0].values())/n:.3f} vs {sum(X[0].values())/n:.3f}  diff {m:+.3f} +- {1.96*s:.3f}   nodes {100*(sum(Y[1].values())/sum(X[1].values())-1):+.1f}%")
if __name__ == "__main__":
    a = evalp(A); print(len(K), "searches"); cmp("rule, master's constants", a, evalp(B))
    def scale(R, target, **p):
        lo, hi = .5, 2
        for _ in range(18):
            k = (lo * hi) ** .5; lo, hi = (k, hi) if sum(evalp(R, k=k, **p)[1].values()) < target else (lo, k)
        return dict(p, k=k)
    N = sum(a[1].values()); p = scale(B, N); cmp(f"rule, same nodes (k={p['k']:.3f})", a, evalp(B, **p))
    for f in (.8, .9, 1.1, 1.25): p = dict(k=f); cmp(f"master, k={f}", a, evalp(A, **p)); cmp(f"rule, k={f}", a, evalp(B, **p))
    for nm, R in (("master", A), ("rule", B)):
        for d in (-2, -1, 1, 2, 4):
            p = scale(R, N, s0=4.96 + d, s1=18.79 + d); cmp(f"{nm}, stability shifted by {d:+d}, k={p['k']:.3f}", a, evalp(R, **p))
        for c in (1.5, 1.9, 2.6, 3.0, 4.0):
            p = scale(R, N, ci=c); cmp(f"{nm}, change factor {c}, k={p['k']:.3f}", a, evalp(R, **p))
