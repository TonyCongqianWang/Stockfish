"""pick fail-highs right after a refutation broke, plus matched ordinary fail-highs, for deep checking"""
from load import *
x=pd.read_pickle('x.pkl')
F=pd.concat([pd.read_csv(f,sep=';',names=C,usecols=['id','nodes','key','fen'],dtype={'key':'uint64'}).assign(f=f[-5]) for f in sorted(glob.glob('e*.csv'))])
rng=np.random.default_rng(1)
y=x[x.fh&(x.d0>=4)&(x.d0<=14)&(x.beta.abs()<2500)&(x.bm!=0)].copy()
y['pm']=pd.cut(y.pmc,[-1,1,3,8,999],labels=False)
y['sm']=((y.se.where(y.se!=32002,y.beta)-y.beta).clip(-250,249)//50)
y['ck']=y.se==32002;y['vd']=y.vis.clip(upper=3);y['prv']=(y.ttb&2)>0
y['kind']=np.where(y.brk&(y.bm!=y.ttm),'switch',np.where(y.r>0,'later','none'))
y['r2']=y.r.clip(upper=2)
key=['d0','sm','ck','pm','vd','cut']
G=[]
ctl={k:v.index.values for k,v in y[y.kind=='none'].groupby(key)}
for kind in ('switch','later'):
  for late in (0,1):
    p=y[(y.kind==kind)&((y.pm==3)==bool(late))].drop_duplicates('nid')
    p=p.sample(min(len(p),700),random_state=2)
    for i,row in zip(p.index,p[key].itertuples(index=False,name=None)):
        if row in ctl: G+= [(i,kind,late,'case'),(rng.choice(ctl[row]),kind,late,'control')]
t=pd.DataFrame(G,columns=['ix','kind','late','arm']);t['pair']=np.arange(len(t))//2
t=t.join(y[['f','id','nodes','key','d0','d','beta','val','se','g','r','pmc']],on='ix').merge(F,on=['f','id','nodes','key'],how='left').drop_duplicates(['pair','arm'])
p0=rng.permutation(t.pair.max()+1);t['ord']=p0[t.pair];t=t.sort_values(['ord','arm']).reset_index(drop=True);t.to_pickle('todo.pkl');print(t.groupby(['kind','late','arm']).size(),t.d0.describe(),t.fen.isna().sum())
