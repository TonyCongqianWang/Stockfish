import json, numpy as np
res = json.load(open("stability_cost.json")); rng = np.random.default_rng(0)
B = [(0, 100), (100, 250), (250, 500), (500, 1000)]
pols = ["mpv1", "mpv2", "mpv3", "mpv2_stable", "mpv3_stable"]
def loss(r, key):
    m = r["picks"][key]; b = r["refbest"]
    return r["refv"][b][0] - r["refv"][m][0], r["refv"][b][1] - r["refv"][m][1]
for lo, hi in B:
    rs = [r for r in res if lo <= r["eval"] < hi]
    print(f"\n=== side-to-move eval {lo}..{hi} cp  ({len(rs)} positions)")
    print(f"{'budget':>7s} {'policy':12s} {'cp loss':>8s} {'E-loss x1000':>13s} {'dE vs mpv1 (95% CI)':>24s} {'blunder>=100cp':>15s} {'%≠mpv1':>7s}")
    for n in (2000, 10000, 50000):
        base = np.array([loss(r, f"mpv1@{n}")[1] for r in rs])
        for p in pols:
            L = np.array([loss(r, f"{p}@{n}") for r in rs])
            d = 1000 * (L[:, 1] - base)
            bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
            ch = np.mean([r["picks"][f"{p}@{n}"] != r["picks"][f"mpv1@{n}"] for r in rs])
            print(f"{n:7d} {p:12s} {L[:,0].mean():8.1f} {1000*L[:,1].mean():13.1f} "
                  f"{d.mean():+8.1f} [{np.percentile(bs,2.5):+6.1f},{np.percentile(bs,97.5):+6.1f}] "
                  f"{100*np.mean(L[:,0] >= 100):14.1f}% {100*ch:6.0f}%")
