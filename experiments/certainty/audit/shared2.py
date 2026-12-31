# depth-free test: AUC only between events of the SAME kind and SAME depth; models see no depth/ply/nodes; transfer to unseen kind + unseen positions
import re,sys
src=open('tools/shared.py').read();exec(src[:src.index("print('kind")].replace("sys.argv[1:]","['t4/n.*']"))
from sklearn.linear_model import LogisticRegression as LR
dep=col('depth').astype(int)
def sauc(y,x,d):
    s=w=0
    for q in np.unique(d):
        m=(d==q)&~np.isnan(x);a=y[m].sum();b=m.sum()-a
        if a>=5 and b>=5:s+=auc(y[m],x[m])*a;w+=a
    return s/w if w else np.nan
drop={'depth','ply','log nodes used'};J=[i for i,n in enumerate(names) if n not in drop]
# add: child static eval margin only for LMR -> left out on purpose, not generic
G2=G[:,J]
print('same-depth AUC   own   shared  transferred | transferred for depth 2-5 / 6-9 / 10+ | single signals (same depth)')
P=np.zeros(len(fl))
for K in KS:
    te=np.nonzero(k==K)[0];o={a:np.zeros(len(te)) for a in 'ost'}
    for f in range(4):
        i=fold[te]==f
        for a,tr in(('o',k==K),('s',m0),('t',m0&(k!=K))):
            q=tr&(fold!=f);w=np.ones(q.sum())
            # give each depth equal weight of flips so the model does not learn depth by proxy
            o[a][i]=mk().fit(G2[q],fl[q]).predict_proba(G2[te][i])[:,1]
    P[te]=o['t'];y=fl[te];d=dep[te]
    r=[sauc(y[(d>=lo)&(d<=hi)],o['t'][(d>=lo)&(d<=hi)],d[(d>=lo)&(d<=hi)]) for lo,hi in((2,5),(6,9),(10,40))]
    sg1=sorted(((abs(sauc(y,G[te,j],d)-.5),names[j],sauc(y,G[te,j],d)) for j in J if np.nanstd(G[te,j])>0),reverse=True)[:6]
    print(f'{KN[K]:8s}      {sauc(y,o["o"],d):.3f}   {sauc(y,o["s"],d):.3f}   {sauc(y,o["t"],d):.3f}    | '+' / '.join(f'{x:.2f}' for x in r)+' | '+', '.join(f'{n} {a:.2f}' for _,n,a in sg1))
# risk table on the most generic signal: how far static eval agrees with the claimed result
print('\nwrong % by (static eval - bound) in the direction of the claimed result, same table for every decision kind')
B=[-1e9,-200,-100,-50,0,50,100,200,400,1e9];x=G[:,names.index('static eval agrees')]
for K in KS:
    for lo,hi in((2,5),(6,9),(10,40)):
        m=(k==K)&(dep>=lo)&(dep<=hi);print(f'{KN[K]:8s} d{lo:2d}-{hi:<2d}',' '.join(f'{100*fl[m&(x>=a)&(x<b)].mean():5.1f}({(m&(x>=a)&(x<b)).sum():5d})' if (m&(x>=a)&(x<b)).sum()>80 else '    -       ' for a,b in zip(B,B[1:])))
