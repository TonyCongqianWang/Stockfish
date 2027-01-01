"""sum.py LOG...: pooled Elo of the chunk lines found in the files (each chunk counted once)"""
import re, sys, math
D = {}
for f in sys.argv[1:]:
    for k, kind, p, e in re.findall(r"chunk (\d+) (plain|fuzz) tc=\S+ penta=([\d,]+) errors=(\d+)", open(f).read()): D[int(k)] = (kind, list(map(int, p.split(","))), int(e))
def show(name, R):
    if not R: return
    t = [sum(c) for c in zip(*(r[1] for r in R))]; n = sum(t); mu = sum(c*i/4 for i, c in enumerate(t))/n
    sd = math.sqrt(sum(c*(i/4-mu)**2 for i, c in enumerate(t))/n/n) or 1e-9; e = lambda p: -400*math.log10(1/p-1)
    print(f"{name}: chunks={len(R)} games={2*n} penta={','.join(map(str,t))} elo={e(mu):.2f} +- {(e(mu+1.96*sd)-e(mu-1.96*sd))/2:.2f} z={(mu-.5)/sd:.2f} errors={sum(r[2] for r in R)}")
for k in ("plain", "fuzz"): show(k, [r for r in D.values() if r[0] == k])
show("all", list(D.values()))
