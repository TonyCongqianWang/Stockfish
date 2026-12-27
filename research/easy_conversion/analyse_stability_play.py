import json, numpy as np
from collections import defaultdict
d = json.load(open("stability_play.json")); pos = {p["fen"]: p["eval"] for p in json.load(open("positions_levels.json"))}
rng = np.random.default_rng(2)
pp = defaultdict(lambda: defaultdict(list)); share = defaultdict(list)
for fen, pol, s, m, n in d:
    pp[pol][fen].append(s); share[pol].append(m / max(n, 1))
pols = ["base", "cmpv2_top", "cmpv2_stable", "cmpv3_stable"]
for lo, hi in [(100, 1000), (100, 250), (250, 500), (500, 1000)]:
    fens = [f for f in pp["base"] if lo <= pos[f] < hi]
    print(f"\n== start eval {lo}..{hi}: {len(fens)} positions, {sum(len(pp['base'][f]) for f in fens)} games/policy")
    print(f"{'policy':14s} {'score':>6s} {'W%':>5s} {'D%':>5s} {'L%':>5s}  {'vs base (paired, 95% CI)':>27s}  {'vs cmpv2_top':>22s}  {'MPV moves':>9s}")
    for p in pols:
        g = [s for f in fens for s in pp[p][f]]
        m = {f: np.mean(pp[p][f]) for f in fens}
        def diff(ref):
            dd = np.array([m[f] - np.mean(pp[ref][f]) for f in fens]); bs = [rng.choice(dd, len(dd)).mean() for _ in range(3000)]
            return f"{dd.mean():+.3f} [{np.percentile(bs,2.5):+.3f},{np.percentile(bs,97.5):+.3f}]"
        print(f"{p:14s} {np.mean(g):6.3f} {100*np.mean([x==1 for x in g]):5.1f} {100*np.mean([x==.5 for x in g]):5.1f} "
              f"{100*np.mean([x==0 for x in g]):5.1f}  {diff('base'):>27s}  {diff('cmpv2_top'):>22s}  {100*np.mean(share[p]):8.0f}%")
