from load import *
x=pd.read_pickle('x.pkl')
# are breaks really 'refutation held at shallow depth, failed deeper'?
b=x[x.brk&x.claim]
print('breaks: search depth minus TT depth',(b.d0-b.ttd).clip(-3,6).value_counts(normalize=True).sort_index().mul(100).round(1).to_dict())
for nm,q in [('all',x[x.d0>=4]),('late',x[(x.d0>=4)&(x.pmc>=9)])]:
    f=q[q.fh]
    print(nm,'share of fail-highs: just switched %.2f%%, broken refutation in history %.2f%%, 2+ broken %.3f%%'%(100*(f.brk&(f.bm!=f.ttm)).mean(),100*(f.r>0).mean(),100*(f.r>1).mean()))
# sequences on late-move children: A cut, A broke, B cut, B broke
l=x[(x.pmc>=9)]; s=l[l.r>=2]
print('late positions',l.nid.nunique(),'with 2+ broken',s.nid.nunique(),'in games',s.g.nunique(),'of',x.g.nunique())
# ordering of outcomes after break, late: next visit
x['nfh']=x.groupby('nid').fh.shift(-1)
for nm,q in [('late',x[x.pmc>=9]),('early',x[x.pmc<9])]:
    a=q[q.fh&(q.d0>=4)&q.nfh.notna()]
    sw=a[a.brk&(a.bm!=a.ttm)];hold=a[a.r==0]
    print(nm,'next visit fails low: after switch %.1f%% (n=%d), after ordinary fail-high %.1f%% (n=%d)'%(100*(1-sw.nfh.astype(float).mean()),len(sw),100*(1-hold.nfh.astype(float).mean()),len(hold)))
# longest examples
top=l[l.r>=3].drop_duplicates('nid').nid.head(400).tolist()
L=x[x.nid.isin(top)].groupby('nid').agg(n=('r','size'),r=('r','max'),b=('brk','sum'),span=('d0',lambda v:v.max()-v.min())).sort_values(['r','span'],ascending=False).head(4)
print(L)
for n in L.index[:2]: print(x[x.nid==n][['nodes','d0','pmc','ttm','ttd','ttv','ttres','beta','bm','val','fh','r']].head(25).to_string())
