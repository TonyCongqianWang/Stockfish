"""pool_miss.py SESSION_LOG.. : pool SYS=1 blocks (header has 'dis 0'), one block per distinct header+rows"""
import re,sys,numpy as np
H=re.compile(r'# (\d+) pos (\d+) dis 0 win 0 syschk (\d+) sysmiss (\d+)((?:(?:\\n|\n)\s*\d+ 1 \d+ \d+ [01]{6} [01]{6} [\d,]+ [\d,]+)*)')
S=set()
for f in sys.argv[1:]:S.update(H.findall(open(f).read()))
for N in sorted({s[0] for s in S},key=int):
    q=[s for s in S if s[0]==N and int(s[1])>200];n=sum(int(s[2]) for s in q);m=sum(int(s[3]) for s in q)
    if not n:continue
    R=[r for s in q for r in re.findall(r'1 (\d+) \d+ ([01]{6}) ([01]{6}) (\d+),(\d+),(\d+) (\d+),(\d+),(\d+),(\d+)',s[4])];assert len(R)==m,(len(R),m)
    p=m/n;print(N,'machines',len(q),'agreed',n,'all missed',m,'= %.2f%% +- %.2f'%(100*p,196*(p*(1-p)/n)**.5))
    e=[(r[1][5],r[2][5]) for r in R];print('  at 8N: neither chose it',sum(a+b=='00' for a,b in e),'| never at any checkpoint in either',sum('1' not in r[1]+r[2] for r in R),'| new search chose it',sum(a=='1' for a,b in e),'| continued chose it',sum(b=='1' for a,b in e))
    g=np.array([list(map(int,r[3:])) for r in R]);print('  broken per search: missed %.3f others %.3f; per move %.2f vs %.2f; gap median %d'%(g[:,2].sum()/g[:,0].sum(),g[:,6].sum()/g[:,4].sum(),g[:,2].mean(),g[:,6].sum()/g[:,3].sum(),np.median([int(r[0]) for r in R])))
