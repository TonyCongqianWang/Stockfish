import warnings;warnings.filterwarnings("ignore")
import sys;sys.path.insert(0,'tools')
from alib import *
from sklearn.ensemble import HistGradientBoostingClassifier as HC
from sklearn.metrics import roc_auc_score as auc
X,pos,fl,co,T,lv=load(sys.argv[1:]);F={n:i for i,n in enumerate(FN)};k=X[:,0].astype(int);W=1/X[:,1]
print(len(X),'events',int(fl.sum()),'flips',len(set(pos)),'positions')
fold=np.random.default_rng(0).integers(0,4,99999)[pos]
cols=[i for i,n in enumerate(FN) if n not in('kind','p','npm')]
def cv(Xs,y,g,w=None):
    o=np.zeros(len(y))
    for f in range(4):
        tr=g!=f;o[g==f]=HC(max_iter=150,learning_rate=.06,max_leaf_nodes=15,min_samples_leaf=60,l2_regularization=10).fit(Xs[tr],y[tr]).predict_proba(Xs[g==f])[:,1]
    return o
def uni(Xs,y,cs):
    r=[]
    for c in cs:
        x=Xs[:,c]
        if len(np.unique(x))<2:continue
        a=auc(y,x);r.append((abs(a-.5),FN[c],a))
    return ', '.join(f'{n} {a:.2f}' for _,n,a in sorted(r,reverse=True)[:9])
S=np.c_[X]
for K in(12,13,14,15):
    for lo,hi in((2,5),(6,40)):
        m=(k==K)&(X[:,F['depth']]>=lo)&(X[:,F['depth']]<=hi)
        if fl[m].sum()<200:continue
        o=cv(X[m][:,cols],fl[m],fold[m]);q=np.argsort(o);t=len(q)//10
        used=X[m,F['used']]
        print(f'\n== {KN[K]} depth {lo}-{hi}: n={m.sum()} flips {fl[m].mean()*100:.1f}%; model AUC {auc(fl[m],o):.3f}; wrong% in riskiest decile {100*fl[m][q[-t:]].mean():.1f}, safest half {100*fl[m][q[:len(q)//2]].mean():.2f}')
        print('   check: flips %.1f%%, precision %.0f%%, recall %.0f%%, cost %.0f nodes = %.2f of the node\'s own cost'%(100*T[m,1].mean(),100*fl[m][T[m,1]==1].mean(),100*T[m,1][fl[m]==1].mean(),co[m].mean(),co[m].mean()/max(1,used.mean())))
        print('   uncertainty signals (AUC):',uni(X[m],fl[m],cols))
        # influence
        for l in(2,4,6):
            I=[];y=[];pl=[]
            for i in np.nonzero(m&(fl==1))[0]:
                L=lv.get(i)
                if L and all((r,l) in L for r in(0,1,2)):I.append(i);y.append(L[0,l][:2]!=L[1,l][:2]);pl.append(L[0,l][:2]!=L[2,l][:2])
            y=np.array(y,int);pl=np.array(pl,int)
            if len(y)>300:
                o2=cv(X[I][:,cols],y,fold[I]);qq=np.argsort(o2);h=len(qq)//4
                print(f'   influence {l} plies up: {100*y.mean():.0f}% [placebo {100*pl.mean():.0f}%] n={len(y)}; predictable AUC {auc(y,o2):.2f}; top quarter {100*y[qq[-h:]].mean():.0f}% [{100*pl[qq[-h:]].mean():.0f}], bottom {100*y[qq[:h]].mean():.0f}% [{100*pl[qq[:h]].mean():.0f}] | {uni(X[I],y,cols) if l==4 else ""}')
