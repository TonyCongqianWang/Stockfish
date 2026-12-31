import sys;sys.path.insert(0,'tools')
from alib import *
X,pos,fl,co,T,lv=load(sys.argv[1:]);F={n:i for i,n in enumerate(FN)};k=X[:,0].astype(int);W=1/X[:,1];dep=X[:,F['depth']]
print(len(X),'events',len(set(pos)),'positions; weighted to population')
def surv(ids,role,l):
    a=b=0;dn=0.
    for i in ids:
        L=lv.get(i)
        if L is None or (0,l) not in L or (role,l) not in L:continue
        w=W[i];b+=w;a+=w*(L[0,l][:2]!=L[role,l][:2])
    return a/b if b else float('nan')
print('kind      depth      n   share%  wrong%(truth)  flips at check, share of true errors caught, check cost | P(ancestor k plies up changes): corrected[placebo] k=1,2,4,6 | nodes per wrong answer fixed | per fix that survives 4 plies')
tw=W.sum()
for K in range(16):
    for lo,hi in((1,3),(4,7),(8,40)):
        m=(k==K)&(dep>=lo)&(dep<=hi)
        if m.sum()<200:continue
        w=W[m];fr=(w*fl[m]).sum()/w.sum();c=(w*np.minimum(co[m],2e5)).sum()/w.sum();ids=np.nonzero(m&(fl==1))[0]
        v1=(w*T[m][:,1]).sum()/w.sum();fixed=(w*(T[m][:,1]*fl[m])).sum()/max(1e-12,(w*fl[m]).sum());s={l:(surv(ids,1,l),surv(ids,2,l)) for l in(1,2,4,6)}
        net=s[4][0]-s[4][1]
        print(f'{KN[K]:8s} {lo:2d}-{hi:<2d} {m.sum():8d} {100*w.sum()/tw:6.2f} {100*fr:7.3f} {100*v1:7.3f} {100*fixed:4.0f}% {c:9.1f}    | '+' '.join(f'{100*a:4.0f}[{100*b:3.0f}]' for a,b in s.values())+f' | {c/max(fr,1e-9):9.0f} | {c/max(fr*net,1e-9):9.0f}  (flips {len(ids)})')
