"""Stage 1: Plackett-Burman screening, 8 runs x 7 two-level factors, each run played against master.
design.py ROW  -> prints the engine options of that row;  design.py fit FILE -> main effects.
FILE has one line per run: ROW p0 p1 p2 p3 p4 (pentanomial counts)."""
import sys, math
G = [1, 1, 1, -1, 1, -1, -1]
ROWS = [G[-i:] + G[:-i] if i else G for i in range(7)] + [[-1] * 7]
LO = [["cLmr=-1024"], [], [], [], [], [], []]
HI = [["cLmr=1024"], ["cHindLo=20"], ["cHindHi=400"], ["cTtLo=20"], ["cTtHi=300"], ["cNear=8", "cNearR=3"], []]
NAMES = ["LMR term -1024 -> +1024", "contested reduced child +1 ply", "settled reduced child -1 ply",
         "contested TT cutoff +1 depth", "settled TT cutoff -1 depth", "near-miss re-search", "DUMMY (noise)"]
opts = lambda r: ["cLmrMid=377"] + sum((HI[j] if ROWS[r][j] > 0 else LO[j] for j in range(7)), [])
if sys.argv[1] != "fit":
    print(" ".join(opts(int(sys.argv[1]))))
else:
    mu = [None] * 8; v = [0] * 8; K = 400 * 4 / math.log(10)
    for l in open(sys.argv[2]):
        r, *p = map(int, l.split()); n = sum(p); m = sum(i * c / 4 for i, c in enumerate(p)) / n
        mu[r] = -400 * math.log10(1 / m - 1); v[r] = sum(c * (i / 4 - m) ** 2 for i, c in enumerate(p)) / n / n * (K / 4 / (m * (1 - m))) ** 2
        print(f"run {r}: games {2*n:6d} elo {mu[r]:+.2f} +- {1.96*math.sqrt(v[r]):.2f}   {' '.join(opts(r))}")
    if None not in mu:
        print(f"mean of all runs {sum(mu)/8:+.2f}")
        for j in range(7):
            print(f"{NAMES[j]:34s} effect {sum(ROWS[r][j]*mu[r] for r in range(8))/4:+.2f} +- {1.96*math.sqrt(sum(v))/4:.2f}")
