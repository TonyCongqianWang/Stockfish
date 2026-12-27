"""Usage: python3 analyse_round.py <results.json>  (paired per position, split by start eval)"""
import json, sys, numpy as np
from collections import defaultdict
d = json.load(open(sys.argv[1])); pos = {p["fen"]: p["eval"] for p in json.load(open("positions_levels.json"))}
rng = np.random.default_rng(3)
pp = defaultdict(lambda: defaultdict(list)); st = defaultdict(lambda: np.zeros(3))
for fen, pol, s, stats in d:
    pp[pol][fen].append(s); st[pol] += [stats["trig"], stats["switch"], stats["moves"]]
pols = ["base"] + sorted(p for p in pp if p != "base")
for lo, hi in [(100, 1000), (100, 250), (250, 500), (500, 1000)]:
    fens = [f for f in pp["base"] if lo <= pos[f] < hi]
    print(f"\n== start eval {lo}..{hi}: {len(fens)} positions, {sum(len(pp['base'][f]) for f in fens)} games/policy")
    print(f"{'policy':28s} {'score':>6s} {'W%':>5s} {'D%':>5s} {'L%':>5s}  {'vs base (paired, 95% CI)':>27s}")
    for p in pols:
        g = [s for f in fens for s in pp[p][f]]
        dd = np.array([np.mean(pp[p][f]) - np.mean(pp["base"][f]) for f in fens])
        bs = [rng.choice(dd, len(dd)).mean() for _ in range(3000)]
        print(f"{p:28s} {np.mean(g):6.3f} {100*np.mean([x==1 for x in g]):5.1f} {100*np.mean([x==.5 for x in g]):5.1f} "
              f"{100*np.mean([x==0 for x in g]):5.1f}  {dd.mean():+.3f} [{np.percentile(bs,2.5):+.3f},{np.percentile(bs,97.5):+.3f}]")
print("\ntrigger / switch rates (share of our moves):")
for p in pols:
    t, s_, m = st[p]
    if t: print(f"  {p:14s} triggered {100*t/m:5.1f}%  switched {100*s_/m:5.1f}%")
