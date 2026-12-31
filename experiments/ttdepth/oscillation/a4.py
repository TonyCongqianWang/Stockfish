from load import *
t=pd.read_pickle('todo.pkl');v=pd.concat([pd.read_csv(f,names=['ix','deep']) for f in glob.glob('v6_*.csv')]).set_index('ix')
t=t.join(v,how='inner').dropna(subset=['deep']);t['false']=t.deep<t.beta;t['m']=t.val-t.beta;t['drop']=(t.deep-t.beta).clip(-300,300)
n=t.groupby('pair').arm.nunique();t=t[t.pair.isin(n[n==2].index)]
print('pairs',t.pair.nunique());rng=np.random.default_rng(0)
B=[(0,1),(1,3),(3,8),(8,20),(20,60),(60,1e9)]
t['mb']=pd.cut(t.m,[-1,0,3,8,20,60,1e9],labels=False)
def ci(q,fn,k=600):
    gs={g:d for g,d in q.groupby('g')};ks=list(gs);r=[fn(pd.concat([gs[a] for a in rng.choice(ks,len(ks))])) for _ in range(k)];return np.nanpercentile(r,[2.5,97.5])
def adj(q):  # controls reweighted to the cases' value-beta margin and depth mix
    c=q[q.arm=='case'];o=q[q.arm=='control'];r=o.groupby('mb')['false'].mean();w=c.mb.value_counts()
    r=r.reindex(w.index);ok=r.notna();return (c.groupby('mb')['false'].mean().reindex(w.index)[ok]*w[ok]).sum()/w[ok].sum()*100-(r[ok]*w[ok]).sum()/w[ok].sum()*100
for (k,l),q in list(t.groupby(['kind','late']))+[(('all late',1),t[t.late==1]),(('all',''),t)]:
    c=q[q.arm=='case'];o=q[q.arm=='control'];f=lambda q:(q[q.arm=='case']['false'].mean()-q[q.arm=='control']['false'].mean())*100
    print(k,'late' if l else 'early',len(c),'false: case %.1f%% control %.1f%% diff CI'%(100*c['false'].mean(),100*o['false'].mean()),ci(q,f,300).round(1),'| margin-adjusted diff %.1f'%adj(q),ci(q,adj,300).round(1),'| median margin %d/%d'%(c.m.median(),o.m.median()))
print(t.groupby(["mb","arm"])["false"].agg(["mean","size"]).round(3).to_string())
c=t[t.arm=='case'];print(c.groupby(c.r.clip(upper=3))['false'].agg(['mean','size']))
print(c.groupby(['late',c.r.clip(upper=3)])['false'].agg(['mean','size']).round(3))
for a,q in t[t.late==1].groupby('arm'): print(a,'late: score drops >=20 below beta %.1f%%, >=50 %.1f%%'%(100*(q['drop']<=-20).mean(),100*(q['drop']<=-50).mean()))
