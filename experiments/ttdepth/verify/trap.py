"""trap.py ENGINE BOOK SECS SEED PART PARTS OUT FILES: positions from ../blindness/blind.py output where master's searches disagreed
or all missed a better move. Every variant gets the same NEW start-up search (so master is not judged on the searches that
selected the position), then 8M nodes: does it have the better move at 1,2,4,8M? Output: sys gap, then 4 bits per variant."""
import subprocess,random,sys,json,time,os
E,B,T,SEED,I,P,OUT=sys.argv[1:8];T=float(T);I=int(I);P=int(P);L=open(B).read().splitlines();N=1000000
V=os.environ.get('TRAPV','|rvMask=6|rvMask=4|rvMask=6 rvRed=3 rvOff=2|rvMask=1').split('|')
R={}
for f in sys.argv[8:]:
    for l in open(f):
        r=json.loads(l);g=r.get('good')
        if not g or '(' in g or ':' in g or r['N']<N:continue
        x=r['V'];w=[a for a in r['A'] if a!=g]
        if not w or not (len(set(r['A']))>1 or 'U' in r) or x.get(w[0]) is None:continue
        R[r['pos']]=(int(len(set(r['A']))==1),x[g]-max(v for m,v in x.items() if m!=g and v is not None),g)
K=sorted(R.items(),key=lambda z:(-z[1][0],hash(z[0]) if 0 else z[0][::-1]))[I::P];random.seed(int(SEED)*100+I)
p=subprocess.Popen([E],stdin=-1,stdout=-1,text=True);t0=time.time();o=open(OUT,'w')
def go(c):
    p.stdin.write(c+'\n');p.stdin.flush();s=[]
    for l in p.stdout:
        k=l.split()
        if l.startswith('bestmove'):return s
        if 'pv' in k and 'nodes' in k:s.append((int(k[k.index('nodes')+1]),k[k.index('pv')+1]))
D={x.split('=')[0]:0 for v in V for x in v.split()};D.update({k:v for k,v in dict(rvRed=2,rvOff=1).items() if k in D});p.stdin.write('setoption name Hash value 64\n')
for pos,(sy,gap,g) in K:
    if time.time()-t0>T:break
    pr=' '.join(random.choice(L).split(';')[0].split()[:4])+' 0 1';b=[]
    for v in V:
        d=dict(D,**dict(x.split('=') for x in v.split()))
        for k,x in d.items():p.stdin.write(f'setoption name {k} value {x}\n')
        go('ucinewgame\nposition fen '+pr+'\ngo nodes 20000');s=go(pos+f'\ngo nodes {8*N}')
        b.append(''.join(str(int(([m for n,m in s if n<=j*N] or [''])[-1]==g)) for j in(1,2,4,8)))
    o.write(f'R {sy} {gap} '+' '.join(b)+'\n');o.flush()
print('done',len(K))
