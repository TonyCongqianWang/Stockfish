"""validate.py JUDGED.json BASE.json[,..] NEW.json[,..]: effect of the best-move-change weight at equal nodes, for the rule and for master."""
import sys, os; J0,X,Y=sys.argv[1:4]; sys.argv=["x",J0,X,Y]
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "grid.py")).read().split("b=evalp(B); a=")[0])
b=evalp(B); a=evalp(A); NA=sum(a[1].values()); N=.975*NA; r=scale(B,N); ref=evalp(B,**r); print(len(K),"ref",r)
for c in (3,4,5,6,8): p=scale(B,N,ci=c); cmp(f"rule   ci={c} k={p['k']:.3f}",ref,evalp(B,**p))
for c in (3,4,5,6,8): p=scale(A,NA,ci=c); cmp(f"master ci={c} k={p['k']:.3f}",a,evalp(A,**p))
p=scale(B,N*1.1); cmp("rule +10% nodes",ref,evalp(B,**p))
