"""pool_arms.py FILES: pool the ARMS=1 rows; paired difference of each arm to K (stopped, nothing erased)"""
import re,sys,numpy as np
S=set()
for f in sys.argv[1:]:S.update(re.findall(r'\bT (\d+) (\d+) ([01]{3}) ([01]{3}) ([01]{3}) ([01]{3}) ([01]{3})\b',open(f).read()))
S={s for s in S if s[0]in('1000','4000')};rng=np.random.default_rng(0)
for nm,q in [('1M',[s for s in S if s[0]=='1000']),('4M',[s for s in S if s[0]=='4000']),('both',list(S)),('both, gap>=100',[s for s in S if int(s[1])>=100])]:
    if len(q)<20:continue
    X=np.array([[[int(c) for c in s[i]] for i in range(2,7)] for s in q]);print(nm,'n',len(q))
    for a,l in enumerate(['uninterrupted','K nothing erased','T table erased','H histories erased','A both erased']):
        d=X[:,a]-X[:,1];b=np.array([d[rng.integers(0,len(d),len(d))].mean(0) for _ in range(2000)])*100;lo,hi=np.percentile(b,[2.5,97.5],axis=0)
        print('  %-19s'%l,(100*X[:,a].mean(0)).round(1),'vs K',' '.join('%+.1f [%.1f,%.1f]'%(100*m,x,y) for m,x,y in zip(d.mean(0),lo,hi)))
    d=X[:,2,2]-X[:,3,2];print('   table minus histories at 4N %.1f +- %.1f'%(100*d.mean(),196*d.std()/len(d)**.5))
