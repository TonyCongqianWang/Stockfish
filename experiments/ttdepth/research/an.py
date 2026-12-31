"""an.py FILES: A = re-searches of reduced fail highs at non-PV nodes (1 in 100), B = rejected reduced moves (1 in 1000)"""
import sys,numpy as np
A=[];B=[]
for f in sys.argv[1:]:
    for l in open(f):
        k=l.split()
        if k[:1]==['A'] and len(k)==14:A.append(list(map(int,k[1:])))
        if k[:1]==['B'] and len(k)==11:B.append(list(map(int,k[1:])))
A=np.array(A);B=np.array(B);P=lambda x:'%5.1f+-%.1f'%(100*x.mean(),196*(x.mean()*(1-x.mean())/len(x))**.5) if len(x)>9 else '    -'
nd,d,cut,mc,tr,rc,m,ok,n1,n2,deep,cap,tt=A.T;g=nd-d
print('A',len(A),'re-search nodes per 1000 of all reduced+re-search nodes here: %.0f'%(1000*n2.sum()/(n1.sum()+n2.sum())))
print('extra plies x margin (v-alpha): n | fail high held | deeper search (+3) agrees with fail high: all / after skipping only those held / refuted ones | share of re-search nodes')
for a,b in((1,1),(2,2),(3,4),(5,99)):
    for lo,hi in((1,5),(6,20),(21,60),(61,9999)):
        s=(g>=a)&(g<=b)&(m>=lo)&(m<=hi)
        if s.sum()>30:print('  +%d-%-2d %4d-%-4d n=%-6d held %s | deep %s / %s / %s | %4.1f%%'%(a,b,lo,hi,s.sum(),P(ok[s]),P(deep[s]),P(deep[s&(ok==1)]),P(deep[s&(ok==0)]),100*n2[s].sum()/n2.sum()))
for n,s in(('cut node',cut==1),('all node',cut==0),('ttMove refuted',tr==1),('not refuted',tr==0),('0 refuted before',rc==0),('1',rc==1),('2+',rc>1)):print('  %-18s n=%-6d held %s deep %s nodes %.1f%%'%(n,s.sum(),P(ok[s]),P(deep[s]),100*n2[s].sum()/n2.sum()))
nd,d,cut,mc,tr,rc,tt,m,o,cap=B.T;g=nd-d
print('B',len(B),'rejected reduced moves: share a deeper search (+2) overturns');
print('  all',P(o))
key=np.clip(g,0,6)*10**6+np.minimum(nd,16)//2*10**4+np.digitize(m,[10,30,60,120,250])*100+np.minimum(mc,20)//5*2+cut
def match(x,y):
    a=b=w=v=0
    for k in np.unique(key[x]):
        p=o[x&(key==k)];q=o[y&(key==k)]
        if len(p) and len(q):
            n=len(p);a+=n*p.mean();b+=n*q.mean();w+=n;r=(p.sum()+q.sum())/(len(p)+len(q));v+=n*n*r*(1-r)*(1/len(p)+1/len(q))
    return '%.2f%% vs matched %.2f%% (diff %+.2f +- %.2f)'%(100*a/w,100*b/w,100*(a-b)/w,196*v**.5/w)
for n,x,y in(('ttMove refuted here',tr==1,(tr==0)&(tt==1)),('ttMove refuted, cut node',(tr==1)&(cut==1),(tr==0)&(tt==1)&(cut==1)),('1+ late fail high refuted here',rc>0,rc==0),('2+',rc>1,rc==0)):
    if x.sum()>30:print('  %-32s share %.1f%% raw %s | %s'%(n,100*x.mean(),P(o[x]),match(x,y)))
