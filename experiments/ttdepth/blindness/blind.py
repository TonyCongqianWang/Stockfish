"""blind.py ENGINE BOOK N SECS SEED OUT: do searches trap themselves on a worse root move?
A: 4 perturbed searches of N nodes. If they disagree, each candidate is judged alone with 4N nodes.
B: one new perturbed search of 8N nodes: how often does an unselected search find the winner?
C: the first A search that missed it goes on to 8N nodes.   Engine prints raw scores and P1 lines."""
ARMS_DOC='''ARMS=1: rebuild the stuck state at N nodes, erase part of it, search 4N more; best move after 1N,2N,4N more
U: never interrupted  K: stopped, nothing erased  T: table erased  H: histories erased  A: both erased'''
import subprocess,random,sys,json,time,re,os
ARMS=os.environ.get('ARMS')=='1'
SYS=os.environ.get('SYS')=='1'   # only look for moves that all four searches miss
E,BOOK,N,T,SEED,OUT=sys.argv[1],sys.argv[2],int(float(sys.argv[3])),float(sys.argv[4]),int(sys.argv[5]),sys.argv[6]
GAP=25;random.seed(SEED);L=open(BOOK).read().splitlines();o=open(OUT,'a')
p=subprocess.Popen([E],stdin=-1,stdout=-1,text=True)
def w(x):p.stdin.write(x+'\n');p.stdin.flush()
def go(cmd):
    w(cmd);ser=[];p1=[];sc=None
    for l in p.stdout:
        k=l.split()
        if l.startswith('bestmove'):return k[1],ser,p1,sc
        if l.startswith('info string P1'):p1.append(k[3:])
        elif 'pv' in k and 'nodes' in k:
            j=k.index('score');v=int(k[j+2]);v=v if k[j+1]=='cp' else (30000 if v>0 else -30000)
            b=1 if 'lowerbound' in k else -1 if 'upperbound' in k else 0
            if b==0:sc=v
            ser.append((int(k[k.index('nodes')+1]),k[k.index('pv')+1],v,b,int(k[k.index('depth')+1])))
def refut(p1,n,g,bad):
    """per root move up to n nodes: [searches, distinct refutations, distinct refutations that broke]"""
    H={}
    for t in p1:
        nn,mv,d,pv,ttm,ttd,ttv,res,beta,bm,val=int(t[0]),t[1],*map(int,t[2:])
        if nn>n or pv:continue
        h=H.setdefault(mv,[0,{},set()]);h[0]+=1
        if h[1].get(ttm,-99999)>=beta and res<beta:h[2].add(ttm)
        if val>=beta:h[1][bm]=max(beta,h[1].get(bm,-99999))
    z=lambda h:[h[0],len(h[1]),len(h[2])]
    O=[z(h) for m,h in H.items() if m not in (g,bad)]
    return dict(good=z(H[g]) if g in H else [0,0,0],others=O)
rf=lambda:' '.join(random.choice(L).split(';')[0].split()[:4])+' 0 1'
def fresh(pos,prime,n,extra=''):
    w('ucinewgame');w('position fen '+prime);go('go nodes 20000');w(pos);return go(f'go nodes {n}{extra}')
def at(ser,n):
    m=None
    for s in ser:
        if s[0]<=n:m=s[1]
    return m
w(f'setoption name Hash value {max(32,N//62500)}');t0=time.time();np_=0
while time.time()-t0<T:
    fen=rf();ms=[];w('ucinewgame');dead=False
    for k in range(random.randrange(6,70)):
        w('position fen '+fen+(' moves '+' '.join(ms) if ms else ''));m,_,_,sc=go('go nodes 5000')
        if m=='(none)' or sc is None or abs(sc)>1200:dead=True;break
        ms.append(m)
    if dead:continue
    pos='position fen '+fen+(' moves '+' '.join(ms) if ms else '')
    PA=[rf() for _ in range(4)];A=[];ok=True
    for q in PA:
        m,s,_,sc=fresh(pos,q,N)
        if sc is None or abs(sc)>1500 or at(s,N) is None:ok=False;break
        A.append(at(s,N))
    if not ok:continue
    np_+=1;rec=dict(seed=SEED,N=N,pos=pos,A=A);c=sorted(set(A));sysm=False
    if SYS and len(c)>1:continue
    if len(c)==1 and (SYS or not ARMS and random.random()<0.2):   # everyone agrees: look for something all of them miss
        w(pos);w('go perft 1');mv=[]
        for l in p.stdout:
            if l.startswith('Nodes searched'):break
            if re.match(r'[a-h][1-8][a-h][1-8][qrbn]?: 1$',l):mv.append(l.split(':')[0])
        rec['sys']=1;R=[]
        for m in mv:
            if m!=c[0]:R.append((fresh(pos,PA[0],N//8,' searchmoves '+m)[3],m))
        R=[r for r in R if r[0] is not None]
        if R:c=[c[0],max(R)[1]]
    if len(c)>1:
        V={m:fresh(pos,PA[0],4*N,' searchmoves '+m)[3] for m in c[:4]};rec['V']=V
        r=sorted(((v,m) for m,v in V.items() if v is not None),reverse=True)
        if len(r)>1 and r[0][0]-r[1][0]>=GAP:
            g=r[0][1]
            if SYS and g!=A[0]:   # the move was picked as the best of many, so check it again
                q=rf();U=[fresh(pos,q,8*N,' searchmoves '+m)[3] for m in (g,A[0])];rec['U']=U
                if None in U or U[0]-U[1]<GAP:g=A[0]
            rec['good']=g
            miss=[i for i,m in enumerate(A) if m!=g]
            if miss and ARMS:
                pr=PA[miss[0]];rec['wrong']=A[miss[0]];R={}
                _,s,_,_=fresh(pos,pr,5*N);R['U']=[at(s,j*N) for j in (2,3,5)]
                for a,cl in dict(K=[],T=['TT'],H=['Histories'],A=['TT','Histories']).items():
                    fresh(pos,pr,N)
                    for x in cl:w('setoption name Clear '+x)
                    w(pos);_,s,_,_=go(f'go nodes {4*N}');R[a]=[at(s,j*N) for j in (1,2,4)]
                rec['arms']=R
            elif miss:
                _,s,p1,_=fresh(pos,rf(),8*N);rec['B']=[at(s,j*N) for j in (1,2,3,4,6,8)]
                _,s,p1,_=fresh(pos,PA[miss[0]],8*N);rec['C']=[at(s,j*N) for j in (1,2,3,4,6,8)]
                rec['wrong']=A[miss[0]];rec['p1']=refut(p1,N,g,A[miss[0]])
    o.write(json.dumps(rec)+'\n');o.flush()
w('quit');print('positions',np_)
