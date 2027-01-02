"""grid.py JUDGED.json BASE.json[,..] NEW.json[,..]: grid over the best-move-change weight and the stability shift for the rule, at equal nodes."""
import sys, os
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tune.py")).read().split("if __name__")[0])
def scale(R, target, **p):
    lo, hi = .5, 2
    for _ in range(18):
        k = (lo * hi) ** .5; lo, hi = (k, hi) if sum(evalp(R, k=k, **p)[1].values()) < target else (lo, k)
    return dict(p, k=k)
b=evalp(B); a=evalp(A); N=.975*sum(a[1].values()); ref=evalp(B,**scale(B,N)); print("reference k",scale(B,N))
for c in (2.229,3,4,5,6,8):
    for d in (0,2,3):
        p=scale(B,N,ci=c,s0=4.96+d,s1=18.79+d); cmp(f"rule ci={c} shift={d} k={p['k']:.3f}",ref,evalp(B,**p))
