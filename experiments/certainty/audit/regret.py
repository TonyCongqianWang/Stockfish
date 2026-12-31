# error size measured by shifted-bound probes: size in {0:<10, 10:10-30, 30:30-100, 100:>=100}; loss = 5/20/60/130 per class
import sys,warnings;warnings.filterwarnings("ignore");sys.path.insert(0,sys.path[0])
from alib import FN; import numpy as np
E=[];cur=None;V={};R=[]
for l in open(sys.argv[1]):
    t=l.split()
    if not t:continue
    if t[0]=='P':cur=int(t[1]);e={};V={}
    elif t[0]=='E' and len(t)==len(FN)+2:e[t[1]]=[float(x) for x in t[2:]]
    elif t[0]=='V' and len(t)==7:V[t[1]]=int(t[2])
    elif t[0]=='S' and len(t)==3 and t[1] in e and t[1] in V:R.append(e[t[1]]+[V[t[1]],int(t[2]),cur])
R=np.array(R);F={n:i for i,n in enumerate(FN)};c=lambda n:R[:,F[n]];k=c('kind').astype(int);y=R[:,-3]>0;s=R[:,-2];pos=R[:,-1].astype(int)
loss=np.where(y,np.select([s==0,s==10,s==30,s==100],[5,20,60,130]),0.)
print(len(R),'decisions',y.sum(),'errors',len(set(pos)),'positions')
def boot(v,g):
    u,i=np.unique(g,return_inverse=True);a=np.bincount(i,v);n=np.bincount(i);r=np.random.default_rng(0)
    return 2*np.std([a[q].sum()/n[q].sum() for q in r.integers(0,len(u),(300,len(u)))])
B=[(0,25),(25,50),(50,100),(100,200),(200,400),(400,9999)]
for name,ks in {'LMR':(11,12),'TTcut':(13,),'NodeLow':(14,),'NodeHigh':(15,)}.items():
    m=np.isin(k,ks)&(c('inchk')==0);sm=abs(c('se')-.5)
    print(f'\n{name}: n={m.sum()} errors={y[m].sum()}\n   |eval-bound|      n   wrong%   share of errors >=30   >=100    expected loss')
    for lo,h in B:
        a=m&(sm>=lo)&(sm<h);e=a&y
        if e.sum()<15:continue
        print(f'   {lo:4d}-{h:4d}  {a.sum():7d}  {100*y[a].mean():5.2f}   {100*(s[e]>=30).mean():5.0f}%              {100*(s[e]>=100).mean():4.0f}%   {loss[a].mean():5.2f} +- {boot(loss[a],pos[a]):.2f}')
