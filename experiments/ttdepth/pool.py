"""pool.py: pooled Elo from pentanomials, e.g. python3 pool.py 1,2,3,4,5 6,7,8,9,10"""
import sys, math
R = [list(map(int, a.split(","))) for a in sys.argv[1:]]
t = [sum(c) for c in zip(*R)]; n = sum(t); mu = sum(c*i/4 for i, c in enumerate(t))/n
sd = math.sqrt(sum(c*(i/4-mu)**2 for i, c in enumerate(t))/n/n); e = lambda p: -400*math.log10(1/p-1)
print(f"games={2*n} penta={t} elo={e(mu):.2f} +- {(e(mu+1.96*sd)-e(mu-1.96*sd))/2:.2f} z={(mu-.5)/sd:.2f} LOS={50*(1+math.erf((mu-.5)/sd/2**.5)):.2f}%")
