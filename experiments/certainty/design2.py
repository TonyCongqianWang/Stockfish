"""Round 2: 2^(4-1) design (resolution IV) on the depth stored in the TT. design2.py ROW | design2.py fit FILE (as design.py)."""
import sys, math
ROWS = [[1 if r >> j & 1 else -1 for j in range(3)] for r in range(8)]
for r in ROWS: r.append(r[0] * r[1] * r[2])
HI = ["sOpp=2", "sType=1", "sNear=1", "sFar=1"]
NAMES = ["contradicts TT entry: stored -2", "unexpected node type: stored -1", "margin < 20: stored -1", "margin >= 100: stored +1"]
opts = lambda r: [HI[j] for j in range(4) if ROWS[r][j] > 0] or ["sOpp=0"]
if sys.argv[1] != "fit":
    print(" ".join(opts(int(sys.argv[1]))))
else:
    P = {}; K = 1600 / math.log(10)
    for l in open(sys.argv[2]):
        r, *p = map(int, l.split()); P[r] = [a + b for a, b in zip(P.get(r, [0] * 5), p)]
    mu, v = {}, {}
    for r, p in sorted(P.items()):
        n = sum(p); m = sum(i * c for i, c in enumerate(p)) / 4 / n; mu[r] = -400 * math.log10(1 / m - 1)
        v[r] = sum(c * (i / 4 - m) ** 2 for i, c in enumerate(p)) / n / n * (K / 4 / (m * (1 - m))) ** 2
        print(f"run {r}: games {2*n:6d} elo {mu[r]:+.2f} +- {1.96*math.sqrt(v[r]):.2f}   {' '.join(opts(r))}")
    mu.setdefault(0, 0.0); v.setdefault(0, 0.0)  # row 0 is master itself, so it is not played
    if len(mu) == 8:
        e = 1.96 * math.sqrt(sum(v.values())) / 4
        for j in range(4): print(f"{NAMES[j]:34s} effect {sum(ROWS[r][j]*mu[r] for r in range(8))/4:+.2f} +- {e:.2f}")
        for a, b in ((0, 1), (0, 2), (1, 2)): print(f"interaction {a}x{b} (= other pair)     {sum(ROWS[r][a]*ROWS[r][b]*mu[r] for r in range(8))/4:+.2f} +- {e:.2f}")
