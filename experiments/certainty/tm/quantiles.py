"""quantiles.py GAMES.pgn: distribution of time per move of `new` relative to `base`, first 30 moves, bootstrap by opening."""
import re, sys, random, collections
D = collections.defaultdict(lambda: {"new": [], "base": []})
for g in re.split(r'(?=\[Event )', open(sys.argv[1]).read())[1:]:
    t = dict(re.findall(r'\[(\w+) "(.*?)"\]', g))
    if t.get("Result", "*") == "*": continue
    for i, x in enumerate(re.findall(r'\{[^}]*?/\d+ ([\d.]+)s, tl=', g)[:60]): D[t["FEN"]][(t["White"], t["Black"])[(i + (t["FEN"].split()[1] == "b")) % 2]].append(float(x))
Q = (.1, .25, .5, .75, .9, .95); F = list(D)
def r(fs):
    o = []
    X = {e: sorted(random.random() * 1e-3 + x for f in fs for x in D[f][e]) for e in ("new", "base")}
    return [X["new"][int(q * len(X["new"]))] / X["base"][int(q * len(X["base"]))] for q in Q] + [sum(X["new"]) / len(X["new"]) * len(X["base"]) / sum(X["base"])]
random.seed(1); m = r(F); b = [r(random.choices(F, k=len(F))) for _ in range(40)]
for i, q in enumerate(Q + ("mean",)): s = (sum((x[i] - m[i]) ** 2 for x in b) / 40) ** .5; print(f"{q}: {100*(m[i]-1):+.1f}% +- {196*s:.1f}", end="; ")
print(len(F), "openings")
