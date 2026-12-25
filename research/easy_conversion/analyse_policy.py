import json, sys, numpy as np
from collections import defaultdict
d = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "policy_results.json"))
pp = defaultdict(lambda: defaultdict(list))
for f, p, s in d: pp[p][f].append(s)
fens = sorted(pp["base"]); rng = np.random.default_rng(1)
print(f"{len(fens)} positions, {len(d)} games")
print(f"{'policy':10s} {'score':>6s} {'W%':>5s} {'D%':>5s} {'L%':>5s}  {'vs base (paired, 95% CI)':>26s}  {'vs mpv':>18s}")
for p in sorted(pp, key=lambda x: (x != "base", x)):
    allg = [s for f in fens for s in pp[p][f]]
    m = {f: np.mean(pp[p][f]) for f in fens}
    def diff(ref):
        dd = np.array([m[f] - np.mean(pp[ref][f]) for f in fens])
        bs = [rng.choice(dd, len(dd)).mean() for _ in range(4000)]
        lo, hi = np.percentile(bs, [2.5, 97.5]); return f"{dd.mean():+.3f} [{lo:+.3f},{hi:+.3f}]"
    print(f"{p:10s} {np.mean(allg):6.3f} {100*np.mean([s==1 for s in allg]):5.1f} {100*np.mean([s==.5 for s in allg]):5.1f}"
          f" {100*np.mean([s==0 for s in allg]):5.1f}  {diff('base'):>26s}  {diff('mpv') if 'mpv' in pp else '':>18s}")
