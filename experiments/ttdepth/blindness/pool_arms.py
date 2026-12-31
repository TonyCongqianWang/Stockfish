"""pool_arms.py FILES: pool the ARMS=1 rows; paired difference of each arm to K (stopped, nothing erased)"""
import re,sys,numpy as np
B={}   # one block per machine, found by its header, so equal rows on one machine all count
for f in sys.argv[1:]:
    t=open(f).read()
    for m in re.finditer(r'# (\d+ pos \d+ dis \d+ win (\d+))[^#]*?syschk 0 sysmiss 0((?:(?:\\n|\s)+T \d+ \d+(?: [01]{3}){5})+)',t):
        r=re.findall(r'T (\d+) (\d+) ([01]{3}) ([01]{3}) ([01]{3}) ([01]{3}) ([01]{3})',m[3])
        if int(m[2])>20:B[m[1]]=r
S=[s for r in B.values() for s in r]
for h,r in B.items():print('#',h,'rows',len(r),' '.join(a+':'+','.join(str(sum(int(s[i][j]) for s in r)) for j in range(3)) for a,i in zip('UKTHA',range(2,7))))
rng=np.random.default_rng(0)
for nm,q in [('1M',[s for s in S if s[0]=='1000']),('4M',[s for s in S if s[0]=='4000']),('both',S),('both, gap>=100',[s for s in S if int(s[1])>=100])]:
    if len(q)<20:continue
    X=np.array([[[int(c) for c in s[i]] for i in range(2,7)] for s in q]);print(nm,'n',len(q))
    for a,l in enumerate(['uninterrupted','K nothing erased','T table erased','H histories erased','A both erased']):
        d=X[:,a]-X[:,1];b=np.array([d[rng.integers(0,len(d),len(d))].mean(0) for _ in range(2000)])*100;lo,hi=np.percentile(b,[2.5,97.5],axis=0)
        print('  %-19s'%l,(100*X[:,a].mean(0)).round(1),'vs K',' '.join('%+.1f [%.1f,%.1f]'%(100*m,x,y) for m,x,y in zip(d.mean(0),lo,hi)))
    d=X[:,2,2]-X[:,3,2];print('   table minus histories at 4N %.1f +- %.1f'%(100*d.mean(),196*d.std()/len(d)**.5))
g=[np.array([[int(s[6][j])-int(s[3][j]) for j in range(3)] for s in S if s[0]==n]) for n in('1000','4000')]
if min(map(len,g))>20:
    d=g[1].mean(0)-g[0].mean(0);e=(g[0].var(0)/len(g[0])+g[1].var(0)/len(g[1]))**.5
    print('gain from erasing both, 4M minus 1M, at 1N 2N 4N:',' '.join('%+.1f +- %.1f'%(100*a,196*b) for a,b in zip(d,e)))
