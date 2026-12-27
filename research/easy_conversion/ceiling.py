import json, numpy as np
from collections import defaultdict
for f in ("endgame_1k.json", "endgame_1k_vs_15k.json"):
    d = defaultdict(list)
    for x in json.load(open(f)): d[x["fen"]].append(x["res"])
    M = np.array(list(d.values())); n = M.shape[1]; w = M.var(axis=1, ddof=1).mean(); b = M.mean(axis=1).var(ddof=1)
    print(f"{f:26s} W/D/L % {100*(M==1).mean():.0f}/{100*(M==.5).mean():.0f}/{100*(M==0).mean():.0f}  positions with all games equal {100*np.mean(np.ptp(M,axis=1)==0):.0f}%  share of variance that is real position difference (max R2): {max(0,1-w/n/b):.2f}")
