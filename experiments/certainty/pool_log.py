"""pool_log.py FILE: pool the pentanomials of all run.py result lines in FILE."""
import re, math, sys
t = [0] * 5
for l in open(sys.argv[1]):
    m = re.search(r'penta=\[(.*?)\]', l)
    if m: t = [a + int(b) for a, b in zip(t, m[1].split(','))]
n = sum(t); mu = sum(c * i / 4 for i, c in enumerate(t)) / n
sd = math.sqrt(sum(c * (i / 4 - mu) ** 2 for i, c in enumerate(t)) / n / n)
e = lambda p: -400 * math.log10(1 / p - 1)
print(f"games={2*n} penta={t} elo={e(mu):.2f} +- {(e(mu+1.96*sd)-e(mu-1.96*sd))/2:.2f}")
