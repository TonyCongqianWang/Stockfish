"""round4_fit.py FILE: pool the pentanomials per rule (workers 1-4 rule A, 5-8 rule B)."""
import sys, math
R = [l.split() for l in open(sys.argv[1]) if l[0] != "#"]; k0 = 400 / math.log(10)
for name, ws in (("A sNear=-1", "1234"), ("B cTtRev=20", "5678")):
    p = [sum(map(int, c)) for c in zip(*[r[1:] for r in R if r[0] in ws])]; N = sum(p)
    m = sum(i * c for i, c in enumerate(p)) / 4 / N; k = k0 / (m * (1 - m))
    s = math.sqrt(sum(c * (i / 4 - m) ** 2 for i, c in enumerate(p))) / N * k; e = -400 * math.log10(1 / m - 1)
    print(f"{name}: games {2*N} {p} elo {e:+.2f} +- {1.96*s:.2f}  z {e/s:.2f}  lower 97.5% limit (2.24 SE) {e-2.24*s:+.2f}")
