"""pool_penta.py FILE: pool all lines 'WORKER p0 p1 p2 p3 p4' into one Elo estimate."""
import math, sys
p = [sum(c) for c in zip(*[list(map(int, l.split()[1:])) for l in open(sys.argv[1]) if l.strip()])]
N = sum(p); m = sum(i * c for i, c in enumerate(p)) / 4 / N
s = math.sqrt(sum(c * (i / 4 - m) ** 2 for i, c in enumerate(p))) / N; k = 400 / math.log(10) / (m * (1 - m))
print(f"games {2*N} {p} elo {-400*math.log10(1/m-1):+.2f} +- {1.96*s*k:.2f}")
