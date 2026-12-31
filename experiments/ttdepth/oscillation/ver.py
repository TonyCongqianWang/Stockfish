import subprocess,sys,time,pandas as pd
i=int(sys.argv[1]);X=int(sys.argv[2]);T=float(sys.argv[3]);t=pd.read_pickle('todo.pkl');t=t[t.ord%4==i]
p=subprocess.Popen(['ver/src/stockfish'],stdin=-1,stdout=-1,text=True)
def w(x):p.stdin.write(x+'\n');p.stdin.flush()
w('setoption name Hash value 32');s=time.time();o=open(f'v{X}_{i}.csv','w');n=0
for ix,fen,d,pair,arm in zip(t.index,t.fen,t.d0,t.pair,t.arm):
    if time.time()-s>T and arm=='case':break
    w('ucinewgame');w('position fen '+fen);w(f'go depth {d+X}');sc=None
    while not (l:=p.stdout.readline()).startswith('bestmove'):
        k=l.split()
        if 'score' in k and 'lowerbound' not in k and 'upperbound' not in k:
            j=k.index('score');v=int(k[j+2]);sc=v if k[j+1]=='cp' else (30000 if v>0 else -30000)
    o.write(f'{ix},{sc}\n');n+=1
w('quit');print(i,n,len(t))
