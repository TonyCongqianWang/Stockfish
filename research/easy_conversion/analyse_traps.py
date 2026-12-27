import json, numpy as np
from scipy.stats import spearmanr
res = json.load(open("metrics.json")); T = json.load(open("trap_rootmoves.json"))
PL = {m: json.load(open(f"playout_{m}.json")) for m in ("pressure", "mild", "sym", "strong")}
rng = np.random.default_rng(0)

def feats(d):
    e = max(d["effort"], 1)
    return {"dens_us": 1000 * d["us"] / e, "dens_them": 1000 * d["them"] / e,
            "rate_us": d["us"] / max(d["lmrus"], 1), "rate_them": d["them"] / max(d["lmrthem"], 1),
            "net_dens": 1000 * (d["us"] - d["them"]) / e, "effort": d["effort"]}

rows, dropped = [], 0
for pi, r in enumerate(res):
    if len(r["cands"]) < 2: continue
    t = T[r["fen"]]
    for c in r["cands"]:
        a, b = t["1000000"].get(c["move"]), t["3000000"].get(c["move"])
        if not a or not b or a["effort"] < 20000 or b["effort"] < 60000:
            dropped += 1; continue
        k = f"{pi}:{c['move']}"
        row = {"pos": pi, "move": c["move"], **{x: c[x] for x in ("eval", "soft", "breadth", "gap", "volatility", "opp_forcing", "material")}}
        row.update({f"{n}_1M": v for n, v in feats(a).items()})
        row.update({f"{n}": v for n, v in feats(b).items()})
        for m, P in PL.items(): row[f"P_{m}"] = np.mean(P[k])
        row["P_ms"] = np.mean(PL["mild"][k] + PL["sym"][k])   # 40 games per candidate
        rows.append(row)
by = {}
for x in rows: by.setdefault(x["pos"], []).append(x)
by = {p: v for p, v in by.items() if len(v) >= 2}
rows = [x for v in by.values() for x in v]
pos_ids = sorted(by)
print(f"{len(pos_ids)} positions, {len(rows)} candidates ({dropped} dropped for low effort)")
m = lambda k: np.mean([x[k] for x in rows])
print(f"mean per 1000 nodes: traps(us) {m('dens_us'):.2f}  traps(them) {m('dens_them'):.2f};  "
      f"trap rate us {m('rate_us'):.3f} them {m('rate_them'):.3f}")

def dm(k): return np.array([x[k] - np.mean([y[k] for y in by[x["pos"]]]) for x in rows], float)
def share_within(k):
    tot = np.var([x[k] for x in rows]); return np.var(dm(k)) / tot if tot else 0

print("\n1) Stability, within-position (1M vs 3M nodes) and share of variance that is within-position")
for f in ("dens_us", "dens_them", "rate_us", "rate_them", "net_dens"):
    r = np.corrcoef(dm(f + "_1M"), dm(f))[0, 1]
    print(f"   {f:10s} r(1M,3M) = {r:5.2f}   within-position share of variance = {share_within(f):.2f}")

idx_by_pos = [[i for i, x in enumerate(rows) if x["pos"] == p] for p in pos_ids]
def pcorr(x, y, z):
    rx = x - np.polyval(np.polyfit(z, x, 1), z); ry = y - np.polyval(np.polyfit(z, y, 1), z)
    return np.corrcoef(rx, ry)[0, 1]
def boot(x, y, z):
    bs = []
    for _ in range(1000):
        idx = [i for p in rng.integers(0, len(pos_ids), len(pos_ids)) for i in idx_by_pos[p]]
        bs.append(pcorr(x[idx], y[idx], z[idx]))
    return np.nanpercentile(bs, [2.5, 97.5])

ev = dm("eval")
print("\n2) Within-position partial correlation (controlling eval) with conversion, 95% bootstrap CI")
print(f"   {'feature':10s}" + "".join(f"{p:>22s}" for p in ("P_pressure", "P_mild", "P_sym", "P_ms", "P_strong")))
for f in ("dens_us", "dens_them", "rate_us", "rate_them", "net_dens"):
    line = f"   {f:10s}"
    for P in ("P_pressure", "P_mild", "P_sym", "P_ms", "P_strong"):
        c = pcorr(dm(f), dm(P), ev); lo, hi = boot(dm(f), dm(P), ev)
        line += f"   {c:5.2f} [{lo:5.2f},{hi:5.2f}]"
    print(line)

print("\n3) Within-position correlation with earlier sharpness metrics")
olds = ("eval", "soft", "breadth", "gap", "volatility", "opp_forcing", "material", "effort")
print(f"   {'':10s}" + "".join(f"{o[:8]:>9s}" for o in olds))
for f in ("dens_us", "dens_them", "net_dens"):
    print(f"   {f:10s}" + "".join(f"{np.corrcoef(dm(f), dm(o))[0,1]:9.2f}" for o in olds))

print("\n4) Policy: pick candidate with fewest traps for us (dens_us), vs top eval")
for P in ("P_pressure", "P_mild", "P_sym", "P_strong"):
    d = []
    for p in pos_ids:
        base = max(by[p], key=lambda x: x["eval"]); ch = min(by[p], key=lambda x: (x["dens_us"], -x["eval"]))
        d.append(ch[P] - base[P])
    d = np.array(d); bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
    print(f"   {P:10s} dP = {d.mean():+.3f} [{np.percentile(bs,2.5):+.3f},{np.percentile(bs,97.5):+.3f}]")
