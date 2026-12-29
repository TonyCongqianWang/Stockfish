import pandas as pd,numpy as np
D=pd.concat([pd.read_csv(f'data/f{i}.csv',header=None,names='d td b tv se ev mg cut tm hit v'.split()) for i in (1,2,3,4)],ignore_index=True)
D=D[D.tm!=1].copy();D['fail']=(D.v<0)*100.
D['m0']=np.minimum(45+4*D.d,87); D['mu']=D.m0-20*(1-D.hit)
# margin/mult is nearly linear in mult: excess (eval-beta) expressed in units of mult => "implied mult at which node is exactly pruned"
D['need']=(D.ev/(D.mg/D.mu)).where(D.mg>0)          # node is pruned iff mult <= need
D['adj']=D.need-D.m0                                 # pruned iff mult adjustment <= adj
D['gap']=pd.cut(D.d-D.td,[-99,1,2,3,4,6,9,99],right=False)
D['grp']=np.where(D.hit==0,'0 miss',np.where(D.td<=-2,'1 hit, eval only',np.where(D.ev!=D.se,'3 eval from TT','2 searched, static eval')))
D['ab']=pd.cut(D.adj,[-60,-40,-30,-20,-10,0,10,20,40],right=False)
def t(X,i):
  print(X.pivot_table(index=i,columns='ab',values='fail',observed=True).round(1).to_string());print(X.pivot_table(index=i,columns='ab',values='fail',aggfunc='size',observed=True).to_string())
t(D,'grp')
for g in ('2 searched, static eval','3 eval from TT'):print('\n',g,'by depth gap');t(D[D.grp==g],'gap')
D['db']=pd.cut(D.d,[0,3,5,8,19],right=False);Z=D[D.adj.between(-30,10)]
print('\nfail near threshold, group x depth');print(Z.pivot_table(index='grp',columns='db',values='fail',aggfunc=['mean','size'],observed=True).round(1).to_string())
print('\nsearched static, gap x depth');Q=Z[Z.grp=='2 searched, static eval'];print(Q.pivot_table(index='gap',columns='db',values='fail',aggfunc=['mean','size'],observed=True).round(1).to_string())
