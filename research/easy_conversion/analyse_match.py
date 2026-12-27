import json, math, sys, numpy as np
from collections import defaultdict
d = json.load(open(sys.argv[1])); ev = {p["fen"]: p["eval"] for p in json.load(open("positions_levels.json"))}
rng = np.random.default_rng(0); elo = lambda s: -400 * math.log10(1 / s - 1)
by = defaultdict(lambda: defaultdict(dict)); st = defaultdict(lambda: np.zeros(3))
for fen, pol, l, seed, s, t in d:
    by[pol][fen].setdefault(seed, {})[l] = s; st[pol] += [t["trig"], t["switch"], t["moves"]]
print(f"{'policy':20s} {'games':>5s} {'score':>6s} {'Elo [95% CI]':>24s} {'as leader':>9s} {'as defender':>11s} {'switched':>8s}")
for pol in by:
    for lo, hi in ((0, 250), (0, 100), (100, 250)):
        f = [[(x[True] + x[False]) / 2 for x in v.values()] for k, v in by[pol].items() if lo <= ev[k] < hi]
        m = np.array([np.mean(x) for x in f]); n = 2 * sum(map(len, f))
        bs = [rng.choice(m, len(m)).mean() for _ in range(4000)]; a, b = np.percentile(bs, [2.5, 97.5])
        L = np.mean([x[True] for k, v in by[pol].items() if lo <= ev[k] < hi for x in v.values()])
        D = np.mean([x[False] for k, v in by[pol].items() if lo <= ev[k] < hi for x in v.values()])
        print(f"{pol if lo==0 and hi==250 else '   eval %d-%d'%(lo,hi):20s} {n:5d} {m.mean():6.3f} {elo(m.mean()):+7.1f} [{elo(a):+6.1f},{elo(b):+6.1f}] {L:9.3f} {D:11.3f} {100*st[pol][1]/st[pol][2]:7.1f}%")
