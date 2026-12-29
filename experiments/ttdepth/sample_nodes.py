import subprocess,random,sys,os,time
i=int(sys.argv[1]);S=os.path.dirname(os.path.abspath(__file__))
L=open(S+'/books/UHO_Lichess_4852_v1.epd').read().splitlines();random.seed(i);random.shuffle(L)
p=subprocess.Popen([S+'/instr2/src/stockfish'],stdin=-1,stdout=-1,text=True,env={**os.environ,'FUTLOG':f'{S}/d2/f{i}.csv'})
def w(x):p.stdin.write(x+'\n');p.stdin.flush()
t=time.time();g=0
while time.time()-t<55:
    fen=' '.join(L[g].split(';')[0].split()[:4])+' 0 1';g+=1;ms=[];w('ucinewgame')
    for k in range(30):  # self-play so later-game phases & warm TT are represented
        w('position fen '+fen+(' moves '+' '.join(ms) if ms else ''));w('go nodes 60000')
        while not (l:=p.stdout.readline()).startswith('bestmove'):pass
        m=l.split()[1]
        if m=='(none)' or time.time()-t>55:break
        ms.append(m)
w('quit');p.wait();print(i,g)
