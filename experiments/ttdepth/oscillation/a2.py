from load import *
import pickle
x=load();x=x[x.pv==0].sort_values(['nid','nodes']).reset_index(drop=True)
R=np.zeros(len(x),int);ret=np.zeros(len(x),bool);cutm=np.zeros(len(x),int);flip=np.zeros(len(x),int);vis=np.zeros(len(x),int)
brk=np.zeros(len(x),bool);last=None
for i,(n,ttm,tr,beta,bm,val) in enumerate(zip(x.nid.values,x.ttm.values,x.ttres.values,x.beta.values,x.bm.values,x.val.values)):
    if n!=last: cuts={};br=set();last=n;f=0;p=None;v=0
    # ttMove refuted earlier at an equal or higher beta, and now fails
    if ttm in cuts and cuts[ttm]>=beta and tr<beta: br.add(ttm);brk[i]=True
    R[i]=len(br);h=val>=beta;vis[i]=v;v+=1
    if p is not None and h!=p:f+=1
    p=h;flip[i]=f
    if h:
        ret[i]=bm in br
        cuts[bm]=max(cuts.get(bm,-99999),beta)
    cutm[i]=len(cuts)
x['r']=R;x['ret']=ret;x['cutm']=cutm;x['flip']=flip;x['vis']=vis;x['brk']=brk
x.to_pickle('x.pkl')
g=x.groupby('nid').agg(n=('nid','size'),r=('r','max'),cutm=('cutm','max'),flip=('flip','max'),pmc=('pmc','median'),cost=('cost','sum'))
g['late']=g.pmc>=9
for l in (False,True):
    q=g[(g.late==l)&(g.n>=3)];print('late' if l else 'early','positions visited 3+ times:',len(q))
    print(' distinct broken refutations %:',(q.r.clip(upper=4).value_counts(normalize=True).sort_index()*100).round(2).to_dict())
    print(' distinct cutoff moves %:',(q.cutm.clip(upper=5).value_counts(normalize=True).sort_index()*100).round(2).to_dict())
    print(' outcome flips %:',(q.flip.clip(upper=5).value_counts(normalize=True).sort_index()*100).round(2).to_dict())
b=x[x.brk];print('breaks',len(b),'then another move cuts',b.fh.mean().round(3))
print('of cuts with a broken move in history, cut move is a previously broken one:',x[(x.r>0)&x.fh].ret.mean().round(3))
# independence null: does r>=2 exceed chance? break prob after r earlier breaks, matched on depth,visit,margin,pmc
x['pr']=x.groupby('nid').r.shift(1).fillna(0)
c=x[x.claim].copy()
c['m']=(c.ttv-c.beta).clip(0,199)//15;c['sm']=((c.se.where(c.se!=32002,c.beta)-c.beta).clip(-250,249)//100);c['vd']=c.vis.clip(upper=4);c['pm']=pd.cut(c.pmc,[-1,1,3,8,999],labels=False);c['dd']=(c.d0-c.ttd).clip(0,4)
c['br2']=c.broke;key=['d0','m','sm','vd','pm','dd']
for nm,q in [('all',c),('late pmc>=9',c[c.pmc>=9])]:
    for tgt in ('broke','switch','coll'):
        for k in (1,2):
            t=q[q.pr==k] if k==1 else q[q.pr>=2]; ctl=q[q.pr==0].groupby(key)[tgt].mean().rename('e')
            j=t.join(ctl,on=key).dropna(subset=['e'])
            if len(j)>20:
                se=np.sqrt(j[tgt].var()/len(j));print(f"{nm} {tgt} earlier broken={k}{'+' if k>1 else ''}: n={len(j)} observed {j[tgt].mean()*100:.1f}% ± {196*se:.1f} matched control {j.e.mean()*100:.1f}%")
