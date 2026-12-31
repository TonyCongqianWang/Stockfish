"""play.py I SECS: short self-play to reach varied positions, then one long logged search each"""
import subprocess,random,sys,os,time
S='/tmp/claude-0/s/440175551934/scratchpad';i=int(sys.argv[1]);T=float(sys.argv[2]);N=int(sys.argv[3]) if len(sys.argv)>3 else 4000000
random.seed(1000+i);L=open(S+'/books/UHO_Lichess_4852_v1.epd').read().splitlines()
def eng(p,env={}):
    p=subprocess.Popen([p],stdin=-1,stdout=-1,text=True,env={**os.environ,**env});return p
def w(p,x):p.stdin.write(x+'\n');p.stdin.flush()
def best(p):
    while not (l:=p.stdout.readline()).startswith('bestmove'):pass
    return l.split()[1]
a=eng(S+'/base/repo/src/stockfish');b=eng(S+'/osc/log/src/stockfish',{'OSCLOG':f'{S}/osc/e{i}.csv'})
w(b,'setoption name Hash value 64');t=time.time();g=0
while time.time()-t<T:
    fen=' '.join(random.choice(L).split(';')[0].split()[:4])+' 0 1';ms=[];w(a,'ucinewgame')
    for k in range(random.randrange(0,60)):
        w(a,'position fen '+fen+(' moves '+' '.join(ms) if ms else ''));w(a,'go nodes 5000');m=best(a)
        if m=='(none)':break
        ms.append(m)
    else:
        w(b,'ucinewgame');w(b,'position fen '+fen+(' moves '+' '.join(ms) if ms else ''));w(b,f'go nodes {N}');best(b);g+=1
w(a,'quit');w(b,'quit');b.wait();print(i,g)
