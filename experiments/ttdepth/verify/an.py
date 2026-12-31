"""an.py FILES: is the rejection of a reduced move overturned by deeper searches, by kind of child fail high?
check = search at newDepth-1, deep = newDepth+2; one probe per rejected move. Intervals treat probes as independent."""
import sys,numpy as np
R=np.array([[int(x) for x in l.split()] for f in sys.argv[1:] for l in open(f) if len(l.split())==19])
nd,d,k,mc,pv,cut,ply,cap,al,v1,c,ck,cn,f,fk,fn,g,gk,gn=R.T
red=nd-d;m=al-v1;chk=c>al;deep=g>al
K={1:'ttMove',2:'no ttMove',4:'switched',8:'no move',16:'TT cutoff'}
print('probes',len(R));P=lambda x:'%5.2f+-%.2f'%(100*x.mean(),196*(x.mean()*(1-x.mean())/max(1,len(x)))**.5) if len(x) else '   -'
print('kind        red   share  overturned: check      full       deep      |of overturned by check, deep agrees |of deep overturns, check finds|check nodes')
for a,b in((1,1),(2,3),(4,99),(2,99)):
    for i,n in list(K.items())+[(0,'2+4 (rule)'),(-1,'all')]:
        s=(red>=a)&(red<=b)&((k==i) if i>0 else (k==2)|(k==4) if i==0 else True)
        if s.sum()<20:continue
        print('%-11s %d-%-2d %5.1f%%  %s %s %s  | %s | %s | %d'%(n,a,b,100*s.mean(),P(chk[s]),P((f>al)[s]),P(deep[s]),P(deep[s&chk]),P(chk[s&deep]),cn[s].mean()))
# is the kind itself informative beyond reduction, depth, margin, move number?
s=red>=2;b=[np.clip(red,0,6),np.minimum(nd,14)//2,np.digitize(m,[10,30,60,120,250]),np.minimum(mc,20)//5]
key=sum(x*10**(2*i) for i,x in enumerate(b));z={}
for i in range(len(R)):
    if s[i]:z.setdefault((key[i]),[]).append(i)
for kk in(2,4,8,16):
    A=B=0;w=0;va=0
    for v in z.values():
        v=np.array(v);x=deep[v[k[v]==kk]];y=deep[v[k[v]==1]]
        if len(x) and len(y):
            W=len(x);A+=W*x.mean();B+=W*y.mean();w+=W;p=(x.sum()+y.sum())/(len(x)+len(y));va+=W*W*p*(1-p)*(1/len(x)+1/len(y))
    if w:print('deep overturn, matched on reduction/depth/margin/move no.: %-10s %.2f%% vs ttMove %.2f%%  diff %+.2f +- %.2f'%(K[kk],100*A/w,100*B/w,100*(A-B)/w,196*va**.5/w))
r=s&((k==2)|(k==4));t=r&chk;print('margin alpha-v1 of rule moves: overturn deep by band',[(lo,P(deep[r&(m>=lo)&(m<hi)]).strip()) for lo,hi in((0,10),(10,30),(30,60),(60,120),(120,9999))])
h=r&~chk;print('rule moves whose rejection survives the check: same refutation %.1f%%, other %.1f%%; later overturned deep: same %s other %s'%(100*np.isin(ck[h],[1]).mean(),100*np.isin(ck[h],[2,4]).mean(),P(deep[h&(ck==1)]),P(deep[h&(ck==4)])))
