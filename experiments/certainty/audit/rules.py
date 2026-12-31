# Do the situations singled out by v13's search patches coincide with high (or low) error rates of MASTER's decisions?
# Direction is fixed in advance from what the patch does: '+' = patch spends more / trusts less there -> expect MORE errors; '-' = spends less -> expect FEWER.
import sys,warnings;warnings.filterwarnings("ignore");sys.path.insert(0,'tools')
from alib import *
X,pos,fl,co,T,lv=load(sys.argv[1:]);F={n:i for i,n in enumerate(FN)};k=X[:,0].astype(int);c=lambda n:X[:,F[n]]
K={n:i for i,n in enumerate(KN)};d=c('depth');rel=(c('ply')+d-c('rd'));place=(c('ply')-d)/(c('ply')+d)
mult=np.minimum(45+4*d,87)-20*(c('tthit')==0);marg=mult*d-(2790*c('impr')+316*(c('sediff')>0))*mult/1024
slack=c('ev')-1-marg   # eval - margin - beta  (beta = alpha+1)
low,high=k==K['NodeLow'],k==K['NodeHigh'];sh=np.isin(k,[K[n] for n in('CFUT','CSEE','HIST','FUT','QSEE')])
R=[('RFP holds by < half a ply of margin (9754ea5)','+',k==K['RFP'],slack<mult/2,d>=4),
('RFP uses TT value > 6 plies too shallow (23e08cb)','+',k==K['RFP'],(c('ev')!=c('se'))&(c('ttd')<d-6),c('ev')!=c('se')),
('quiet futility while best value is low (4871b60)','+',k==K['FUT'],c('best')<c('se')-14,c('best')>-9999),
('shallow pruning in long lines (82dd827)','+',sh,rel>8,d>0),
('LMR at expected all-nodes (79ad287)','+',k==K['LMRfull'],c('cut')==0,d>0),
('LMR far down the line (3030f49)','-',k==K['LMRfull'],place>0,d>0),
('LMR with lower-bound TT entry (v11)','+',k==K['LMRfull'],c('ttb')==2,d>0),
('null move before a singular test (186f78e)','+',k==K['NMP'],(c('ttm')>0)&(c('ttb').astype(int)&2>0)&(c('ttd')>=d-3),d>=6),
('node result contradicts its TT entry (92624a5)','+',low|high,(low&(c('ttb')==2)&(c('ttv')>0)&(c('ttv')<9999))|(high&(c('ttb')==1)&(c('ttv')<=0)),d>0)]
rng=np.random.default_rng(1)
print(len(X),'events',len(set(pos)),'positions\nerror rate inside the rule vs same decision, same depth outside it')
for name,sgn,kk,inn,ok in R:
    m=kk&ok;y=fl[m];i=inn[m];g=pos[m];cell=(k[m]*100+np.minimum(d[m],25)).astype(int)
    u,ci=np.unique(cell,return_inverse=True);n0=np.bincount(ci,~i);e0=np.bincount(ci,y*(~i));p0=np.where(n0>0,e0/np.maximum(n0,1),np.nan)[ci]
    ex=np.where(np.isnan(p0),0,p0);use=i&~np.isnan(p0)
    if use.sum()<100:print(f'{name:52s} too few ({use.sum()})');continue
    uu,gi=np.unique(g,return_inverse=True);a=np.bincount(gi,y*use);b=np.bincount(gi,ex*use);r=a.sum()/b.sum()
    B=[(lambda j:a[j].sum()/max(1e-9,b[j].sum()))(rng.integers(0,len(uu),len(uu))) for _ in range(500)];lo,hi=np.percentile(B,[2.5,97.5])
    print(f'{name:52s} expect {sgn}  errors x{r:.2f} [{lo:.2f},{hi:.2f}]  inside n={use.sum()} ({100*y[use].mean():.2f}%)  {"AS PREDICTED" if (sgn=="+" and lo>1) or (sgn=="-" and hi<1) else "OPPOSITE" if (sgn=="+" and hi<1) or (sgn=="-" and lo>1) else "unclear"}')
