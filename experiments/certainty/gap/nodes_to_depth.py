import subprocess,math,re,os
from concurrent.futures import ThreadPoolExecutor as T
B="../conf/src/stockfish"; C={"off":(99,2,0),"3/2":(3,2,0),"2/2":(2,2,0),"3/2 high":(3,2,1),"3/3":(3,3,0)}
fs=sorted(f for f in os.listdir(".") if re.fullmatch(r"c\d\d",f))
def run(a):
    k,f,d=a; s,g,h=C[k]
    i=f"setoption name kStreak value {s}\nsetoption name kGap value {g}\nsetoption name kHigh value {h}\nbench 16 1 {d} {f} depth\nquit\n"
    o=subprocess.run([B],input=i,capture_output=True,text=True); return a,int(re.search(r"Nodes searched\s+: (\d+)",o.stderr+o.stdout)[1])
D=(11,15)
with T(4) as t: R=dict(t.map(run,[(k,f,d) for d in D for f in fs for k in C]))
for d in D:
    for k in C:
        x=[math.log(R[k,f,d]/R["off",f,d]) for f in fs]; m=sum(x)/len(x); s=(sum((y-m)**2 for y in x)/(len(x)-1)/len(x))**.5
        print(f"depth {d} streak/gap {k:9s} nodes {100*m:+.1f}% +- {196*s:.1f}%")
