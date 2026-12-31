# how far does a corrected wrong decision travel, vs placebo (same extra search, old answer kept)
import sys;sys.path.insert(0,'tools')
from alib import *
X,pos,fl,co,T,lv=load(sys.argv[1:]);F={n:i for i,n in enumerate(FN)};k=X[:,0].astype(int)
print(len(X),'events',int(fl.sum()),'flips',len(set(pos)),'positions')
def boot(d,g):
    u,inv=np.unique(g,return_inverse=True);s=np.bincount(inv,d);n=np.bincount(inv);r=np.random.default_rng(1)
    b=[(lambda j:s[j].sum()/n[j].sum())(r.integers(0,len(u),len(u))) for _ in range(400)];return np.std(b)
for name,ks in [('all',(12,13,14,15))]+[(KN[q],(q,)) for q in(12,13,14,15)]:
    ids=[i for i in np.nonzero(np.isin(k,ks)&(fl==1))[0] if i in lv]
    print(f'\n{name}: {len(ids)} corrected errors, median ply {np.median(X[ids,F["ply"]]) if ids else 0}')
    for l in(1,2,3,4,6,8,10,12):
        c=[];p=[];g=[]
        for i in ids:
            L=lv[i]
            if all((r,l) in L for r in(0,1,2)):c.append(L[0,l][:2]!=L[1,l][:2]);p.append(L[0,l][:2]!=L[2,l][:2]);g.append(pos[i])
        if len(c)<100:continue
        c,p,g=map(np.array,(c,p,g));d=c.astype(float)-p
        print(f'  {l:2d} plies up: n={len(c):5d} changed {100*c.mean():5.1f}% placebo {100*p.mean():5.1f}%  net {100*d.mean():5.1f} +- {200*boot(d,g):.1f}')
    c=[];p=[];vc=[];vp=[];g=[]
    for i in ids:
        R={r:v for (r,l),v in lv[i].items() if v[4]==0}
        if len(R)==3:
            c.append(R[0][:2]!=R[1][:2]);p.append(R[0][:2]!=R[2][:2]);vc.append(abs(R[0][5]-R[1][5]));vp.append(abs(R[0][5]-R[2][5]));g.append(pos[i])
    if len(c)>50:
        c,p,g=map(np.array,(c,p,g));d=c.astype(float)-p;vc=np.minimum(vc,100);vp=np.minimum(vp,100);dv=(vc-vp).astype(float)
        print(f'  ROOT: n={len(c)} outcome changed {100*c.mean():.1f}% placebo {100*p.mean():.1f}% net {100*d.mean():.1f} +- {200*boot(d,g):.1f}; |value change| {vc.mean():.2f} vs {vp.mean():.2f}, net {dv.mean():.2f} +- {2*boot(dv,g):.2f}')
