import json, random, statistics as st
import numpy as np, sys
MODE = sys.argv[1] if len(sys.argv) > 1 else "pressure"

res = json.load(open("metrics.json"))
P = json.load(open(f"playout_{MODE}.json"))
S = json.load(open("playout_strong.json"))
# metric name -> sign such that larger (sign*metric) is predicted 'easier'
METRICS = {"eval": +1, "wdl": +1, "soft": +1, "breadth": +1, "gap": -1, "volatility": -1,
           "shallow_swing": -1, "opp_forcing": -1, "opp_breadth": -1, "material": -1}

rows = []
for pi, r in enumerate(res):
    if len(r["cands"]) < 2: continue
    for c in r["cands"]:
        k = f"{pi}:{c['move']}"
        rows.append({"pos": pi, **c, "P": np.mean(P[k]), "nP": len(P[k]), "S": np.mean(S[k])})
pos_ids = sorted({x["pos"] for x in rows})
by = {p: [x for x in rows if x["pos"] == p] for p in pos_ids}

print(f"{len(pos_ids)} positions, {len(rows)} candidates")
print(f"mean conversion under pressure: {np.mean([x['P'] for x in rows]):.3f}, "
      f"at full strength: {np.mean([x['S'] for x in rows]):.3f}")
# signal vs noise: between-candidate variance of P within positions vs binomial noise
within = [x["P"] - np.mean([y["P"] for y in by[x["pos"]]]) for x in rows]
noise = np.mean([x["P"] * (1 - x["P"]) / x["nP"] for x in rows])
print(f"within-position var of P: {np.var(within):.4f}   expected from sampling noise: {noise:.4f}\n")

def demean(key):
    return np.array([x[key] - np.mean([y[key] for y in by[x["pos"]]]) for x in rows], float)

yP = demean("P"); ev = demean("eval")
print("Within-position association with conversion-under-pressure (P)")
print(f"{'metric':14s} {'corr':>6s} {'partial|eval':>12s} {'boot95%':>16s}")
rng = np.random.default_rng(0)
def pcorr(x, y, z):
    if np.std(x) == 0: return 0.0
    if z is None: return np.corrcoef(x, y)[0, 1]
    rx = x - np.polyval(np.polyfit(z, x, 1), z); ry = y - np.polyval(np.polyfit(z, y, 1), z)
    return np.corrcoef(rx, ry)[0, 1]
for m, sgn in METRICS.items():
    x = sgn * demean(m)
    c = pcorr(x, yP, None); pc = pcorr(x, yP, ev) if m != "eval" else c
    bs = []
    idx_by_pos = [[i for i, r in enumerate(rows) if r["pos"] == p] for p in pos_ids]
    for _ in range(1000):
        idx = [i for p in rng.integers(0, len(pos_ids), len(pos_ids)) for i in idx_by_pos[p]]
        bs.append(pcorr(x[idx], yP[idx], ev[idx] if m != "eval" else None))
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    print(f"{m:14s} {c:6.2f} {pc:12.2f}   [{lo:5.2f},{hi:5.2f}]")

print("\nPolicy: choose among candidates by metric (ties -> higher eval)")
print(f"{'policy':14s} {'P(pressure)':>11s} {'dP vs best':>16s} {'S(strong)':>9s} {'evalcost':>8s} {'%changed':>8s}")
def choose(p, m, sgn):
    return max(by[p], key=lambda x: (sgn * x[m], x["eval"]))
base = {p: choose(p, "eval", 1) for p in pos_ids}
pols = dict(METRICS); pols["oracle"] = None
for m, sgn in pols.items():
    ch = {p: (max(by[p], key=lambda x: x["P"]) if m == "oracle" else choose(p, m, sgn)) for p in pos_ids}
    d = np.array([ch[p]["P"] - base[p]["P"] for p in pos_ids])
    bs = [np.mean(rng.choice(d, len(d))) for _ in range(2000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"{m:14s} {np.mean([ch[p]['P'] for p in pos_ids]):11.3f} {d.mean():+6.3f} [{lo:+.2f},{hi:+.2f}]"
          f" {np.mean([ch[p]['S'] for p in pos_ids]):9.3f} {np.mean([base[p]['eval']-ch[p]['eval'] for p in pos_ids]):8.1f}"
          f" {100*np.mean([ch[p]['move'] != base[p]['move'] for p in pos_ids]):7.0f}%")

# combined score: eval-adjusted 'soft' with a sharpness penalty (in centipawn-ish units)
print("\nCorrelation matrix between metrics (within-position):")
ks = list(METRICS)
M = np.array([demean(k) for k in ks])
C = np.corrcoef(M)
print(" " * 14 + "".join(f"{k[:6]:>7s}" for k in ks))
for i, k in enumerate(ks):
    print(f"{k:14s}" + "".join(f"{C[i,j]:7.2f}" for j in range(len(ks))))
