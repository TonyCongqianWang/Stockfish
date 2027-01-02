"""fit_time.py FITBASE FITNEW VALBASE VALNEW: constants of the stability and best-move-change terms that give the rule master's distribution of move times."""
import sys, os, itertools, random
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from match_time import *
Q = (.05, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95)
def obj(a, b):
    q = [math.log(y / x) for x, y in zip(quant(a, Q), quant(b, Q))]
    ph = [paired(a, b, lambda k, _: lo <= k[1] // 2 < lo + 10)[0] for lo in (0, 10, 20)]
    fc = [paired(a, b, j=j)[0] for j in (2, 3)]
    tt = math.log(sum(v[0] for v in b.values()) / sum(v[0] for v in a.values()))
    return sum(x * x for x in q) / len(q) + .3 * sum(x * x for x in ph) / 3 + .5 * sum(x * x for x in fc) / 2 + .5 * tt * tt
def run(c): return obj(a, sim(B, SPEED, s0=P0["s0"] + c[0], s1=P0["s1"] + c[1], ic=c[2], ib=c[3])), c
A, B, C, D = (load(x) for x in sys.argv[1:5]); a = sim(A)
if __name__ == "__main__":
    grid = list(itertools.product((0, .5, 1., 1.5, 2.), (-1., -.5, 0, .5, 1.), (2.229, 2.35, 2.45, 2.55, 2.7, 2.9), (1.05, 1.065, 1.077, 1.09)))
    with ProcessPoolExecutor(4) as ex: R = sorted(ex.map(run, grid, chunksize=8))
    print("default", "%.5f" % run((0, 0, 2.229, 1.077))[0]); [print("%.5f" % o, c) for o, c in R[:12]]
    v = sim(C); c = R[0][1]
    for nm, p in (("default", {}), ("flat 1.05", dict(k=1.05)), ("fitted", dict(s0=P0["s0"] + c[0], s1=P0["s1"] + c[1], ic=c[2], ib=c[3]))):
        b = sim(D, SPEED, **p); print("VALIDATION", nm, "objective %.5f" % obj(v, b), "quantiles", ["%.3f" % (y / x) for x, y in zip(quant(v, Q), quant(b, Q))]); report(v, b)
