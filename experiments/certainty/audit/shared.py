# Is there ONE certainty estimate? Train on all other decision kinds, test on the held-out kind, always on unseen positions.
import sys;sys.path.insert(0,'tools')
from alib import *
from sklearn.ensemble import HistGradientBoostingClassifier as HC
from sklearn.metrics import roc_auc_score as auc
X,pos,fl,co,T,lv=load(sys.argv[1:]);F={n:i for i,n in enumerate(FN)};k=X[:,0].astype(int)
# failing-high result or failing-low result; orient features toward the claimed outcome
high=np.isin(k,(1,2,3,4,15))|((k==13)&(X[:,F['V']]>0));sg=np.where(high,1.,-1.)
def col(n):return X[:,F[n]]
val=lambda n,bad:np.where(col(n)==bad,np.nan,col(n)*sg)
gen={'depth':col('depth'),'ply':col('ply'),'margin V-bound':col('V')*sg,'static eval agrees':val('se',9999),'tt value agrees':val('ttv',9999),
 'tt depth-depth':np.where(col('tthit')>0,col('ttd')-col('depth'),np.nan),'tt bound agrees':np.where(high,(col('ttb').astype(int)&2)>0,(col('ttb').astype(int)&1)>0).astype(float),
 'correction size':col('corr'),'correction dir':col('corrdelta')*sg,'log nodes used':np.log1p(col('used')),'expected type':np.where(high,col('cut'),1-col('cut')),
 'ttPv':col('ttpv'),'improving agrees':np.where(high,col('impr'),1-col('impr')),'eval swing':col('sediff')*sg,'|eval swing|':abs(col('sediff')),'child cutoffs':col('cutcnt'),'has ttmove':col('ttm')}
G=np.c_[tuple(gen.values())];names=list(gen);fold=np.random.default_rng(0).integers(0,4,99999)[pos]
mk=lambda:HC(max_iter=150,learning_rate=.06,max_leaf_nodes=15,min_samples_leaf=60,l2_regularization=10)
rng=np.random.default_rng(2);KS=(12,13,14,15);m0=np.isin(k,KS)
print('kind       n    flips | own model  shared(all kinds)  transferred(other kinds only) | best single generic signals')
for K in KS:
    te=k==K;y=fl[te];o={a:np.zeros(te.sum()) for a in 'ost'};fk=fold[te]
    for f in range(4):
        for a,tr in(('o',te),('s',m0),('t',m0&~te)):
            q=tr&(fold!=f);o[a][fk==f]=mk().fit(G[q],fl[q]).predict_proba(G[te][fk==f])[:,1]
    single=[]
    for j,n in enumerate(names):
        x=G[te,j];g=~np.isnan(x)
        if g.sum()>500 and 20<y[g].sum()<g.sum():a=auc(y[g],x[g]);single.append((abs(a-.5),n,a))
    print(f'{KN[K]:8s}{te.sum():7d} {100*y.mean():5.1f}% |  {auc(y,o["o"]):.3f}      {auc(y,o["s"]):.3f}             {auc(y,o["t"]):.3f}               | '+', '.join(f'{n} {a:.2f}' for _,n,a in sorted(single,reverse=True)[:6]))
