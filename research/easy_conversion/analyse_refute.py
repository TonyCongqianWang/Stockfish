import glob, sys, numpy as np
from collections import defaultdict
from sklearn.ensemble import HistGradientBoostingClassifier as C, HistGradientBoostingRegressor as Rg
from sklearn.metrics import roc_auc_score, r2_score
dt = np.dtype([(k, "<u8") for k in ("key",)] + [(k, "<u4") for k in ("pawn","minor","npw","npb","mat")] + [(k, "<i2") for k in ("pieceTo","prev","loss","margin","seval","hist")]
              + [("corr","<i4")] + [(k,"i1") for k in ("depth","ttDepth","ply")] + [("npm","u1"),("flags","u1")])
KEYS = {"CONTROL one per search": lambda d: d["flags"] * 0, "CONTROL side to move": lambda d: d["flags"] & 1, "CONTROL shuffled pawn": lambda d: np.random.default_rng(0).permutation(d["pawn"]), "pawn": lambda d: d["pawn"], "minor": lambda d: d["minor"], "nonpawn(both)": lambda d: d["npw"].astype("u8") << 32 | d["npb"], "material": lambda d: d["mat"].astype("u8") * 2 + (d["flags"] & 1),
        "piece-to": lambda d: d["pieceTo"], "prev-move": lambda d: d["prev"], "prev+piece-to": lambda d: d["prev"].astype("i8") * 100000 + d["pieceTo"], "pawn+piece-to": lambda d: d["pawn"].astype("u8") << 16 | d["pieceTo"].astype("u8")}
X, y, L, grp, new, T, n_ = [], [], [], [], [], defaultdict(list), 0
for g, f in enumerate(sorted(glob.glob(sys.argv[1] + "/*.bin"))):
    d = np.fromfile(f, dt)[:30000]; ev = (d["loss"] > 0).astype(float); fl = d["flags"]
    X.append(np.c_[d["depth"], d["ttDepth"], d["depth"] - d["ttDepth"], d["margin"], d["seval"], d["hist"], np.abs(d["corr"]), d["corr"], d["ply"], d["npm"], *((fl >> b) & 1 for b in range(1, 6))].astype("f4"))
    y.append(ev); L.append(np.minimum(d["loss"], 300)); grp.append(np.full(len(d), g))
    _, first = np.unique(d["key"], return_index=True); m = np.zeros(len(d), bool); m[first] = True; new.append(m)
X, y, L, grp, new = map(np.concatenate, (X, y, L, grp, new))
print(f"{len(y)} events, refuted {100*y.mean():.1f}%, mean loss when refuted {L[y>0].mean():.0f} internal units; {100*new.mean():.0f}% in unseen positions")
fold = grp % 2; p = np.zeros(len(y)); q = p.copy()
for k in (0, 1):   # cross-fitted baseline
    p[fold == k] = C(max_iter=150).fit(X[fold != k], y[fold != k]).predict_proba(X[fold == k])[:, 1]; q[fold == k] = Rg(max_iter=150).fit(X[fold != k], L[fold != k]).predict(X[fold == k])
ry, rl = y - p, L - q; F = {}
for name, fn in KEYS.items():
    a, b, off = np.zeros(len(y)), np.zeros(len(y)), 0
    for f in sorted(glob.glob(sys.argv[1] + "/*.bin")):
        ks = fn(np.fromfile(f, dt)[:30000]).tolist(); s = defaultdict(lambda: [0, 0., 0.])
        for i, k in enumerate(ks, off):
            t = s[k]; a[i] = t[1] / (t[0] + 8); b[i] = t[2] / (t[0] + 8)     # read before update
            t[0] += 1; t[1] += ry[i]; t[2] += rl[i]
        off += len(ks)
    F[name] = (a, b)
def score(ca, cb):   # linear combination on top of the baseline, fitted on the other fold, scored on unseen positions
    P, Q = p.copy(), q.copy()
    for k in (0, 1):
        tr, te = (fold != k) & new, fold == k
        if ca: A = np.c_[tuple(ca)]; P[te] += A[te] @ np.linalg.lstsq(A[tr], ry[tr], rcond=None)[0]; B = np.c_[tuple(cb)]; Q[te] += B[te] @ np.linalg.lstsq(B[tr], rl[tr], rcond=None)[0]
    return roc_auc_score(y[new], P[new]), r2_score(y[new], P[new]), r2_score(L[new], Q[new])
print(f"{'predictor':28s} AUC   R2(refuted)  R2(loss)     [unseen positions, cross-fitted]")
show = lambda n, r: print(f"{n:28s} {r[0]:.3f}   {r[1]:.4f}     {r[2]:.4f}")
show("baseline (depth, margin, ...)", score([], []))
for n, (a, b) in F.items(): show("+ " + n, score([a], [b]))
K = [k for k in F if "CONTROL" not in k]; c = F["CONTROL side to move"]
show("control + all keys", score([c[0]] + [F[k][0] for k in K], [c[1]] + [F[k][1] for k in K]))
A = np.c_[tuple(F[k][0] for k in K)]; full = p.copy()
for k in (0, 1): tr = (fold != k) & new; full[fold == k] += A[fold == k] @ np.linalg.lstsq(A[tr], ry[tr], rcond=None)[0]
print("\nmargin-only vs baseline vs history: share refuted among the safest x% of events (unseen positions)")
for x in (10, 25, 50): print(f"  safest {x}%: " + "  ".join(f"{n} {100*y[new][np.argsort(s[new])[:int(new.sum()*x/100)]].mean():.2f}%" for n, s in (("margin", -X[:, 3]), ("baseline", p), ("with history", full))))
sel = new & (X[:, 3] < 428)
print("same, only events below the existing shortcut margin (428):"); [print(f"  safest {x}%: " + "  ".join(f"{n} {100*y[sel][np.argsort(s[sel])[:int(sel.sum()*x/100)]].mean():.2f}%" for n, s in (("margin", -X[:, 3]), ("baseline", p), ("with history", full)))) for x in (10, 25, 50)]
