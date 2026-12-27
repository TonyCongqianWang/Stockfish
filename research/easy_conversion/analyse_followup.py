import json, numpy as np
from collections import defaultdict
rng = np.random.default_rng(0)
ci = lambda d: "%+.3f [%+.3f,%+.3f]" % (np.mean(d), *np.percentile([rng.choice(d, len(d)).mean() for _ in range(4000)], [2.5, 97.5]))
d = json.load(open("match_10k.json")); m = defaultdict(lambda: defaultdict(list))
for fen, pol, l, seed, s, _ in d: m[pol, l][fen].append(s)
print("Match by role: patched minus base in the same role, per position")
for pol in dict.fromkeys(x[1] for x in d):
    if pol != "base": print(f"  {pol:20s} leading {ci([np.mean(v)-np.mean(m['base',True][f]) for f,v in m[pol,True].items()])}   defending {ci([np.mean(v)-np.mean(m['base',False][f]) for f,v in m[pol,False].items()])}")
A = {k: defaultdict(list) for k in ("1k", "15k")}; T = {}
for k in A:
    for x in json.load(open(f"endgame_{k}.json")): A[k][x["type"], x["fen"]].append(x["res"])
g = {t: np.array([np.mean(A["15k"][p]) - np.mean(A["1k"][p]) for p in A["1k"] if p[0] == t]) for t in "QRBN"}
print("Endgames: score gain from 1k to 15k nodes")
for t in "QRBN": print(f"  {t} {ci(g[t])}")
bs = [rng.choice(g["Q"], len(g["Q"])).mean() - rng.choice(g["R"], len(g["R"])).mean() for _ in range(4000)]
print("  Q minus R: %+.3f [%+.3f,%+.3f]" % (g["Q"].mean()-g["R"].mean(), *np.percentile(bs, [2.5, 97.5])))
pairs = defaultdict(list)
for fen, pol, l, seed, s, _ in d:
    if pol == "base": pairs[fen, seed].append(s)
print("base control: pairs summing to exactly 1:", np.mean([sum(v) == 1 for v in pairs.values()]))
