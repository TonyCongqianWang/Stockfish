"""telemetry.py GAMES.pgn: time, nodes, speed and time left per move of engine `new` against `base`, paired by opening (both colours)."""
import re, sys, math, collections
G = re.split(r'(?=\[Event )', open(sys.argv[1]).read())[1:]
acc = collections.defaultdict(lambda: collections.defaultdict(lambda: [0.0] * 5))  # bin -> pair -> [t, n, tl, moves] new, base
bins = [(0, 10), (10, 20), (20, 30), (30, 45), (45, 70), (70, 999)]
D = collections.defaultdict(lambda: {"new": [0, 0, 0, 0, 0], "base": [0, 0, 0, 0, 0]}); ng = 0
for g in G:
    tag = dict(re.findall(r'\[(\w+) "(.*?)"\]', g))
    if tag.get("Result", "*") == "*": continue
    ng += 1
    side = [tag["White"], tag["Black"]]; s = 1 if tag.get("FEN", " w ").split()[1] == "b" else 0
    ms = re.findall(r'\{([^}]*?)/(\d+) ([\d.]+)s, tl=([\d.]+)s, n=(\d+)', g)
    for i, (_, d, t, tl, n) in enumerate(ms):
        e = side[(i + s) % 2]; k = i // 2
        for b in bins + [(0, 999)]:
            if b[0] <= k < b[1]:
                x = D[b, tag["FEN"]][e]
                for j, v in enumerate((float(t), int(n), float(tl), int(d), 1)): x[j] += v
print(ng, "games")
def st(x):
    m = sum(x) / len(x); return m, 1.96 * (sum((y - m) ** 2 for y in x) / (len(x) - 1) / len(x)) ** .5
for b in bins + [(0, 999)]:
    R = [v for (bb, _), v in D.items() if bb == b and v["new"][4] and v["base"][4]]
    f = lambda c, q: st([100 * math.log(max(1e-9, r["new"][c] / r["new"][q]) / max(1e-9, r["base"][c] / r["base"][q])) for r in R])
    dl = st([r["new"][2] / r["new"][4] - r["base"][2] / r["base"][4] for r in R]); dd = st([r["new"][3] / r["new"][4] - r["base"][3] / r["base"][4] for r in R])
    print("moves %3d-%-3d n=%3d  time/move %+5.1f%% +-%4.1f  nodes/move %+5.1f%% +-%4.1f  speed %+5.1f%% +-%4.1f  time left %+.3fs +-%.3f  depth %+.2f +-%.2f" %
          (*b, len(R), *f(0, 4), *f(1, 4), *f(1, 0), *dl, *dd))
