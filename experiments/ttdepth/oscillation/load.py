import pandas as pd,numpy as np,glob
C='id nodes key d0 d ply pv cut pmc red ttm ttd ttb ttv ttres beta bm val mc se cost fen'.split()
def load(fen=False):
    D=[]
    for f in sorted(glob.glob('/tmp/claude-0/s/440175551934/scratchpad/osc/e*.csv')):
        x=pd.read_csv(f,sep=';',names=C,usecols=None if fen else C[:-1],dtype={'key':'uint64'});x['f']=f[-5];D.append(x)
    x=pd.concat(D,ignore_index=True);x['g']=x.f+'_'+x.id.astype(str)
    x['nid']=x.groupby(['g','key'],sort=False).ngroup()
    # claim: TT said "ttMove refutes, value>=beta" and the search tested ttMove again
    x['claim']=(x.ttb&2>0)&(x.ttm!=0)&(x.ttv>=x.beta)&(x.ttv.abs()<30000)&(x.ttres!=32002)&(x.pv==0)
    x['fh']=x.val>=x.beta
    x['broke']=x.claim&(x.ttres<x.beta)
    x['switch']=x.broke&x.fh; x['coll']=x.broke&~x.fh
    return x
