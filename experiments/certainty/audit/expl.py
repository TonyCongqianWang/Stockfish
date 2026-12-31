# UCB question: at EQUAL history score and depth, are moves with few history observations wrongly rejected more often?
import sys,warnings;warnings.filterwarnings("ignore");sys.path.insert(0,'tools')
from alib import *
from sklearn.ensemble import HistGradientBoostingClassifier as HC
from sklearn.metrics import roc_auc_score as auc
X,pos,fl,co,T,lv=load(['t5/h.*']);F={n:i for i,n in enumerate(FN)};k=X[:,0].astype(int);c=lambda n:X[:,F[n]]
q=(c('cap')==0)&(c('chk')==0);print(len(X),'events',len(set(pos)),'positions')
fold=np.random.default_rng(0).integers(0,4,99999)[pos];W=1/X[:,1];dep=c('depth').astype(int)
hist=c('hm')*.07*30+c('hc1')+c('hc2')+c('hp');cnt={'main':c('nm'),'cont1':c('n1'),'cont2':c('n2'),'pawn':c('np'),'cont1+2':c('n1')+c('n2')}
base=[i for i,n in enumerate(FN) if n not in('kind','p','npm','nm','n1','n2','np')];cn=[F[n] for n in('nm','n1','n2','np')]
def boot(d,g):
    u,inv=np.unique(g,return_inverse=True);s=np.bincount(inv,d,len(u));r=np.random.default_rng(1);return np.std([s[r.integers(0,len(u),len(u))].sum() for _ in range(300)])
for K in(8,9,10,12):
    m=q&(k==K);y=fl[m]
    if y.sum()<100:print(KN[K],'too few flips',int(y.sum()));continue
    print(f'\n{KN[K]}: n={m.sum()} errors={int(y.sum())}')
    # expected errors from (depth, history decile, static-margin quartile) cells; compare observed/expected by count bin
    d=np.minimum(dep[m],14);h=hist[m];s=c('se')[m];cell=np.zeros(m.sum(),int)
    for dd in np.unique(d):
        a=d==dd
        if a.sum()<50:cell[a]=dd*100;continue
        hq=np.searchsorted(np.quantile(h[a],np.arange(.1,1,.1)),h[a]);sq=np.searchsorted(np.quantile(s[a],[.25,.5,.75]),s[a]);cell[a]=dd*100+hq*4+sq
    u,inv=np.unique(cell,return_inverse=True);exp=(np.bincount(inv,y)/np.bincount(inv))[inv]
    for n in('main','cont1','cont2','pawn'):
        v=cnt[n][m];b=[(-1,0),(0,2),(2,8),(8,32),(32,128),(128,1e9)];o=[]
        for lo,hi in b:
            a=(v>lo)&(v<=hi)
            o.append(f'{y[a].sum()/exp[a].sum():.2f}+-{2*boot((y-exp)[a],pos[m][a])/exp[a].sum():.2f}({a.sum()})' if a.sum()>100 and exp[a].sum()>8 else '   -   ')
        print(f'  observed/expected errors by #observations in {n:5s} 0|1-2|3-8|9-32|33-128|>128:',' '.join(o))
    r=[]
    for cs in(base,base+cn):
        p=np.zeros(m.sum())
        for f in range(4):
            tr=fold[m]!=f;p[~tr]=HC(max_iter=150,learning_rate=.05,max_leaf_nodes=15,min_samples_leaf=60,l2_regularization=10,random_state=0).fit(X[m][tr][:,cs],y[tr]).predict_proba(X[m][~tr][:,cs])[:,1]
        r.append(p)
    rng=np.random.default_rng(3);g=pos[m];uu=np.unique(g);ix={z:np.nonzero(g==z)[0] for z in uu};D=[]
    for _ in range(100):
        i=np.concatenate([ix[z] for z in rng.choice(uu,len(uu))]);D.append(auc(y[i],r[1][i])-auc(y[i],r[0][i]))
    print(f'  model AUC without counts {auc(y,r[0]):.4f}, with counts {auc(y,r[1]):.4f}, gain {auc(y,r[1])-auc(y,r[0]):+.4f} +- {2*np.std(D):.4f}')
