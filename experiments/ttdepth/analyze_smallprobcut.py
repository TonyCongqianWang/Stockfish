import pandas as pd,numpy as np
D=pd.concat([pd.read_csv(f'd2/f{i}.csv',header=None,names='d td m cut pv chk ok n'.split()) for i in (1,2,3,4)])
D['gap']=(D.d-D.td).clip(0);D['mb']=pd.cut(D.m,[20,75,125,175,225,300,404,550,800,3000],right=False);D['fail']=100.*(1-D.ok)
print(len(D));
for a,f in (('fail','mean'),('fail','size'),('n','mean')):print('\n',a,f);print(D.pivot_table(index='gap',columns='mb',values=a,aggfunc=f,observed=False).round(1).to_string())
D['db']=pd.cut(D.d,[0,3,5,8,12,50],right=False);print(D[(D.m>=130+80*D.gap)&(D.gap<=6)&~((D.m>=404)&(D.gap<=4))].groupby('db',observed=False)[['fail','n']].agg(['mean','size']).round(1).to_string())
X=D[(D.m>=130+80*D.gap)&(D.gap<=6)&~((D.m>=404)&(D.gap<=4))];print('extra cut by slope: fail',X.fail.mean().round(2),' node share % ',100*X.n.sum()/D.n.sum());Y=D[(D.m>=404)&(D.gap<=4)];print('master cut: fail',Y.fail.mean().round(2),len(Y));print(X.groupby(['cut','pv']).fail.agg(['mean','size']))
