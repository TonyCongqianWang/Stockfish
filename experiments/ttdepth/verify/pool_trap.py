"""pool_trap.py FILES: pool the R rows of trap.py; paired difference of each variant to master, bootstrap over positions"""
import re,sys,os,numpy as np
V=(os.environ.get('TRAPV') or 'master|rule (depth-2)|switched only|rule, one ply shallower|ttMove only (control)').split('|');S=set();Q=[]
for f in sys.argv[1:]:
    for b in re.finditer(r'(?:R [01] \d+(?: [01]{4}){5}(?:\\n|\s)+){15,}',open(f).read()):
        r=tuple(re.findall(r'R ([01]) (\d+) ([01]{4}) ([01]{4}) ([01]{4}) ([01]{4}) ([01]{4})',b[0]))
        if r not in S:S.add(r);Q.append(r);print('# block',len(r))
R=[x for r in Q for x in r];g=np.random.default_rng(0)
def show(n,q):
    if len(q)<15:return
    X=np.array([[[int(c) for c in x[i]] for i in range(2,7)] for x in q]);print(n,'n',len(q),' share that has the better move at 1,2,4,8M nodes')
    X=np.concatenate([X,X.mean(2,keepdims=True)],2);ix=g.integers(0,len(q),(2000,len(q)))
    for a,l in enumerate(V):
        d=X[:,a]-X[:,0];b=100*np.array([d[i].mean(0) for i in ix]);lo,hi=np.percentile(b,[2.5,97.5],axis=0)
        print('  %-24s'%l,(100*X[:,a].mean(0)).round(1),'vs master (last: mean of the four)',' '.join('%+.1f[%.1f,%.1f]'%(100*m,x,y) for m,x,y in zip(d.mean(0),lo,hi)))
    for a,l in enumerate(V):
        s=X[:,a,0]==0;print('  missed at 1M, has it at 8M: %-24s %d of %d = %.1f%%'%(l,X[s,a,3].sum(),s.sum(),100*X[s,a,3].mean()))
show('searches disagreed',[x for x in R if x[0]=='0']);show('gap>=100',[x for x in R if x[0]=='0' and int(x[1])>=100]);show('all four searches missed it',[x for x in R if x[0]=='1'])
