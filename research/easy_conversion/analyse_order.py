"""Which moves cost what, and which cut? argv: log files. Sampled nodes (1/16); rows are searched moves in order."""
import sys, numpy as np
T = np.dtype([("id", "u4"), ("nodes", "u4"), ("hist", "i4"), ("depth", "u1"), ("cat", "u1"), ("rank", "u1"), ("flags", "u1")])
ds = []
for i, f in enumerate(sys.argv[1:]):
    x = np.fromfile(f, T); y = np.zeros(len(x), [("node", "i8")] + T.descr); y["node"] = (i << 40) + x["id"].astype("i8")
    for k in T.names: y[k] = x[k]
    ds.append(y)
d = np.concatenate(ds); d = d[np.argsort(d["node"], kind="stable")]; d = d[d["cat"] < 2]
u, inv = np.unique(d["node"], return_inverse=True); cutn = np.bincount(inv, (d["flags"] & 8) > 0) > 0
tot = np.bincount(inv, d["nodes"]); print(len(u), "sampled nodes,", len(d), "moves")
first = np.zeros(len(d), bool); first[np.r_[0, np.flatnonzero(np.diff(d["node"])) + 1]] = True; tt = (d["flags"] & 4) > 0; cut = (d["flags"] & 8) > 0
failed = d["cat"] == 1; ttfail = np.bincount(inv, tt & ~cut) > 0; c = cutn[inv]
print("\nnodes with a late cutoff: where the pre-cutoff nodes went")
for n, m in (("no TT move", (d["cat"] == 0) & c), ("TT move failed", failed & c & ttfail[inv])):
    w = d["nodes"][m & ~cut].sum(); print(f"  {n:15s} pre-cutoff nodes {w}: TT move itself {100*d['nodes'][m & ~cut & tt].sum()/w:.0f}%, captures {100*d['nodes'][m & ~cut & ~tt & (d['flags'] & 1 > 0)].sum()/w:.0f}%, quiets {100*d['nodes'][m & ~cut & ~tt & (d['flags'] & 1 == 0)].sum()/w:.0f}%; the cutoff move costs {d['nodes'][m & cut].mean():.0f} nodes on average, failed tries {d['nodes'][m & ~cut].mean():.0f}")
    q = np.sort(np.bincount(inv[m & ~cut], d["nodes"][m & ~cut])); q = q[q > 0]; print(f"      concentration: the costliest 1% of these nodes hold {100*q[-max(1, len(q)//100):].sum()/q.sum():.0f}% of the waste")
m = (d["cat"] == 0) & (d["flags"] & 16 > 0) & (d["depth"] >= 4) & (d["rank"] <= 8)
print("\nexpected cut nodes without TT move, depth >= 4: chance to cut and cost by move type (cost of failed tries, in units of the node-type average at that depth)")
avg = np.bincount(d["depth"][m], d["nodes"][m], 256) / np.maximum(1, np.bincount(d["depth"][m], minlength=256)); rel = d["nodes"] / np.maximum(avg[d["depth"]], 1)
for n, s in (("quiet", d["flags"] & 3 == 0), ("quiet check", d["flags"] & 3 == 2), ("capture", d["flags"] & 3 == 1), ("capture check", d["flags"] & 3 == 3)):
    for rn, rr in (("1st", d["rank"] == 1), ("2nd-3rd", (d["rank"] > 1) & (d["rank"] <= 3)), ("later", d["rank"] > 3)):
        z = m & s & rr
        if z.sum() > 100: p = cut[z].mean(); k = rel[z].mean(); print(f"  {n:14s}{rn:8s} n={z.sum():6d}  P(cut) {p:.2f}  relative cost {k:.2f}  chance/cost {p/k:.2f}")
