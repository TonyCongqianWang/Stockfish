"""pool_trap.py SESSION_LOG.. : pool the compact lines found in text files. Rows with sys=1 of rounds before the parser fix are invalid; only sys=0 is used."""
import re,sys,numpy as np
P=re.compile(r'(?<![\d.])(\d+) ([01]) (\d+) (\d+) ([01]{6}) ([01]{6}) (\d+),(\d+),(\d+) (\d+),(\d+),(\d+),(\d+)')
S=set()
for f in sys.argv[1:]:
    for l in open(f):S.update(P.findall(l))
S=[r for r in S if r[1]=='0' and r[0] in('1000','4000')];rng=np.random.default_rng(0)
for N in('1000','4000'):
    R=[r for r in S if r[0]==N]
    if len(R)<30:continue
    B=np.array([[int(c) for c in r[4]] for r in R]);C=np.array([[int(c) for c in r[5]] for r in R]);gap=np.array([int(r[2]) for r in R])
    g=np.array([list(map(int,r[6:9])) for r in R]);o=np.array([list(map(int,r[9:13])) for r in R])
    for nm,k in (('all',gap>0),('gap>=100',gap>=100)):
        d=C[k]-B[k];bs=np.array([d[rng.integers(0,len(d),len(d))].mean(0) for _ in range(3000)])*100
        print(f'N={N}k {nm} n={k.sum()} at 1,2,3,4,6,8N\n  fresh ',(100*B[k].mean(0)).round(1),'\n  stuck ',(100*C[k].mean(0)).round(1),'\n  diff  ',(100*d.mean(0)).round(1),'lo',np.percentile(bs,2.5,axis=0).round(1),'hi',np.percentile(bs,97.5,axis=0).round(1))
        print('  never by 8N: both %.1f%% stuck only %.1f%% fresh only %.1f%%'%tuple(100*x.mean() for x in((C[k][:,5]==0)&(B[k][:,5]==0),(C[k][:,5]==0)&(B[k][:,5]==1),(C[k][:,5]==1)&(B[k][:,5]==0))))
    f=B[:,0]==0;d=B[f];print('  fresh runs that miss at N (n=%d), then:'%f.sum(),(100*d.mean(0)).round(1))
    m=g[:,0]>1;s=lambda a,b:a.sum()/b.sum()
    print('  refutations broken: missed move %.3f per search, %.2f per position; other moves %.3f per search, %.2f per move'%(s(g[m,2],g[m,0]),g[m,2].mean(),s(o[:,3],o[:,1]),s(o[:,3],o[:,0])))
    for a,b in((0,0),(1,1),(2,99)):
        q=m&(g[:,2]>=a)&(g[:,2]<=b);print(f'   {a}-{b} broken n={q.sum()}: stuck finds by 2N/8N {100*C[q][:,1].mean():.0f}/{100*C[q][:,5].mean():.0f}%, fresh {100*B[q][:,1].mean():.0f}/{100*B[q][:,5].mean():.0f}%')
