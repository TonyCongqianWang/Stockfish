import json, sys, numpy as np
rng = np.random.default_rng(0)
for fn in sys.argv[1:]:
    d = json.load(open(fn)); print(f"\n== {fn}: {len(d)} games")
    P = {}
    for x in d: P.setdefault((x["type"], x["fen"]), []).append(x)
    pos = [(t, v[0]["eval"], v[0]["pred"], np.mean([y["res"] for y in v]), np.mean([y["plies"] for y in v if y["res"] == 1] or [np.nan])) for (t, _), v in P.items()]
    print("type  n   mean eval | WDL-predicted  actual  actual-predicted [95% CI] | plies to win || actual by eval 50-100 100-150 150-250 250-400")
    for t in "QRBN":
        r = np.array([p[1:] for p in pos if p[0] == t]); dd = r[:, 2] - r[:, 1]
        bs = [rng.choice(dd, len(dd)).mean() for _ in range(3000)]
        cells = " ".join(f"{r[(r[:,0]>=a)&(r[:,0]<b)][:,2].mean():.2f}(n={((r[:,0]>=a)&(r[:,0]<b)).sum()})" for a, b in ((50,100),(100,150),(150,250),(250,400)))
        print(f"{t}   {len(r):3d}   {r[:,0].mean():6.0f}    |   {r[:,1].mean():.3f}      {r[:,2].mean():.3f}   {dd.mean():+.3f} [{np.percentile(bs,2.5):+.3f},{np.percentile(bs,97.5):+.3f}] | {np.nanmean(r[:,3]):5.0f} || {cells}")
    # regression: result ~ eval-bucket + type (R is the reference), bootstrap over positions
    A = np.array([[*(float(a <= p[1] < b) for a, b in ((50,100),(100,150),(150,250),(250,400))), (p[1]-200)/100, *(float(p[0] == t) for t in "QBN")] for p in pos]); y = np.array([p[3] for p in pos])
    f = lambda i: np.linalg.lstsq(A[i], y[i], rcond=None)[0][5:]
    c = f(np.arange(len(y))); bs = np.array([f(rng.integers(0, len(y), len(y))) for _ in range(1000)])
    for j, t in enumerate("QBN"): print(f"   same eval, {t} vs R: {c[j]:+.3f} [{np.percentile(bs[:,j],2.5):+.3f},{np.percentile(bs[:,j],97.5):+.3f}]")
