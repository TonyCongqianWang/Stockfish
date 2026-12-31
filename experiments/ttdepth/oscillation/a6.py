from load import *
x=pd.read_pickle('x.pkl');x['pr']=x.groupby('nid').r.shift(1).fillna(0);c=x[x.claim].copy()
c['m']=pd.cut(c.ttv-c.beta,[-1,0,1,3,8,20,60,1e9],labels=False);c['dd']=(c.d0-c.ttd).clip(-1,6);c['db']=c.d0.clip(upper=14);c['vd']=c.vis.clip(upper=4);c['pm']=pd.cut(c.pmc,[-1,1,3,8,999],labels=False);c['sm']=((c.se.where(c.se!=32002,c.beta)-c.beta).clip(-200,199)//100)
key=['db','m','dd','vd','pm','sm'];rng=np.random.default_rng(0)
for nm,q in [('all',c),('late',c[c.pmc>=9]),('early',c[c.pmc<9])]:
  for tg in ('broke','switch'):
    j=q[q.pr>=1].join(q[q.pr==0].groupby(key)[tg].mean().rename('e'),on=key).dropna(subset=['e'])
    a=j.groupby('g').agg(o=(tg,'sum'),e=('e','sum'),n=('e','size'));B=[(lambda s:s.o.sum()/s.e.sum())(a.sample(len(a),replace=True,random_state=i)) for i in range(500)]
    print(nm,tg,'n',len(j),'games',len(a),'obs %.1f%% exp %.1f%% ratio %.2f CI'%(100*a.o.sum()/a.n.sum(),100*a.e.sum()/a.n.sum(),a.o.sum()/a.e.sum()),np.percentile(B,[2.5,97.5]).round(2))
