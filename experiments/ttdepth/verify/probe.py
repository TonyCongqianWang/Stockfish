"""probe.py ENGINE BOOK NODES SECS SEED OUT: logs re-searches of rejected reduced moves (engine built with -DRVLOG), new search per position"""
import subprocess,random,sys,time,os
E,B,N,T,SEED,OUT=sys.argv[1:];random.seed(int(SEED));L=open(B).read().splitlines();t=time.time();n=0
p=subprocess.Popen([E],stdin=-1,stdout=-1,text=True,env=dict(os.environ,RVLOG=OUT))
def go(c):
    p.stdin.write(c+'\n');p.stdin.flush()
    for l in p.stdout:
        if l.startswith('bestmove'):return l.split()[1]
p.stdin.write('setoption name Hash value 64\n')
while time.time()-t<float(T):
    fen=' '.join(random.choice(L).split(';')[0].split()[:4])+' 0 1';ms=[];p.stdin.write('ucinewgame\n')
    for k in range(random.randrange(4,60)):
        m=go('position fen '+fen+' moves '+' '.join(ms)+'\ngo nodes 2000')
        if m=='(none)':break
        ms.append(m)
    else:
        p.stdin.write('ucinewgame\n');go('position fen '+fen+' moves '+' '.join(ms)+f'\ngo nodes {N}');n+=1
p.stdin.write('quit\n');p.stdin.flush();p.wait();print('positions',n)
