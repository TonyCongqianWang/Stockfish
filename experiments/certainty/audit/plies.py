# How many plies of depth is each certainty signal worth for a node result (what goes into the TT)?
# logit(error) = f(kind) + a*log2(depth) + signals; ply-equivalent at depth d = depth change giving the same error change. Bootstrap by position; split-half check.
import sys,warnings;warnings.filterwarnings("ignore");sys.path.insert(0,'tools')
from alib import *
from sklearn.linear_model import LogisticRegression as LR
from sklearn.metrics import roc_auc_score as auc
X,pos,fl,co,T,lv=load(['t4/n.*','t6/s.*']);F={n:i for i,n in enumerate(FN)};k=X[:,0].astype(int);c=lambda n:X[:,F[n]]
nl,nh=KN.index('NodeLow'),KN.index('NodeHigh');m=np.isin(k,(nl,nh))&(c('depth')>=2);X=X[m];fl=fl[m];pos=pos[m];T=T[m];k=k[m]
hi=(k==nh);s=np.where(hi,1,-1);ttv=c('ttv');has=(c('ttb')>0)&(ttv<9000);b=c('ttb').astype(int);d=c('depth')
opp=has&np.where(hi,((b&1)>0)&(ttv<=0),((b&2)>0)&(ttv>0));agree=has&np.where(hi,((b&2)>0)&(ttv>0),((b&1)>0)&(ttv<=0))
marg=np.where(hi,c('V')-1,-c('V'));se=np.where(c('inchk')>0,np.nan,(c('se')-.5)*s)
S={'TT entry says opposite':opp,'  opposite and entry depth>=d-3':opp&(c('ttd')>=d-3),'TT entry agrees':agree,'fail-soft margin 0-4':marg<5,'fail-soft margin 5-19':(marg>=5)&(marg<20),'fail-soft margin >=100':marg>=100,
'static eval against by >50':se<-50,'static eval within 50':abs(se)<=50,'static eval agrees by >200':se>200,'node type unexpected':np.where(hi,c('cut')==0,c('cut')==1),'in check':c('inchk')>0,'big correction':c('corr')>np.median(c('corr'))*2}
N=list(S);G=np.c_[tuple(np.asarray(v,float) for v in S.values())];D=np.log2(d);Z=np.c_[hi,D,hi*D,G]
def fit(i):
    w=LR(C=10,max_iter=300).fit(Z[i],fl[i]).coef_[0];a=w[1]+w[2]/2;return w[3:]/a,a   # shift in log2(depth); positive = like deeper
u=np.unique(pos);ix={p:np.nonzero(pos==p)[0] for p in u};rng=np.random.default_rng(0);p0,a=fit(np.arange(len(fl)))
B=np.array([fit(np.concatenate([ix[p] for p in rng.choice(u,len(u))]))[0] for _ in range(60)]);e=2*B.std(0)
print(f'{len(fl)} node results, {int(fl.sum())} wrong; slope per doubling of depth {a:.2f} logits')
print(f'{"signal":36s} share%  wrong%   worth, in plies at depth 8   at depth 14')
for j,n in enumerate(N):
    q=lambda D0:D0*(2**np.clip(p0[j],-6,3)-1);g=G[:,j]>0
    print(f'{n:36s} {100*g.mean():5.1f}  {100*fl[g].mean():6.2f}   {q(8):+6.1f}  [{8*(2**np.clip(p0[j]-e[j],-6,3)-1):+.1f},{8*(2**np.clip(p0[j]+e[j],-6,3)-1):+.1f}]     {q(14):+6.1f}')
h=np.isin(pos,u[::2]);
for nm,Q in(('depth+kind only (what the TT stores)',Z[:,:3]),('+ certainty signals',Z)):
    o=np.zeros(len(fl))
    for A,Bb in((h,~h),(~h,h)):o[Bb]=LR(C=10,max_iter=300).fit(Q[A],fl[A]).decision_function(Q[Bb])
    print(f'{nm:40s} AUC on unseen positions {auc(fl,o):.3f}')
