import subprocess,re,math,sys,random
from concurrent.futures import ThreadPoolExecutor as T
import os
B={k:k+"/src/stockfish" for k in ("plain2","shadow","rule2")}; B["plain"]="../plainpgo/src/stockfish"
N=sys.argv[1]; D="../ntd/"; fs=sorted(f for f in os.listdir(D) if re.fullmatch(r"c\d\d",f))
def run(k,f):
    r,w=os.pipe()
    p=subprocess.Popen([B[k]],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True); p.stdin.write(f"bench 16 1 {N} {D}{f} nodes\nquit\n"); p.stdin.close(); o=p.stdout.read()
    _,_,u=os.wait4(p.pid,0); p.returncode=0
    return int(re.search(r"Nodes searched\s+: (\d+)",o)[1]),u.ru_utime
def lane(j):
    out=[]; rnd=random.Random(j)
    for f in fs:
        for _ in range(3):
            ks=list(B); rnd.shuffle(ks); v={k:run(k,f) for k in ks}; out.append({k:math.log(v[k][0]/v[k][1]) for k in B})
    return out
with T(3) as t: R=sum(t.map(lane,range(1)),[])
def sh(n,x):
    m=sum(x)/len(x); s=(sum((y-m)**2 for y in x)/(len(x)-1)/len(x))**.5; print(f"{n:22s} {100*m:+.2f}% +- {196*s:.2f}%  n={len(x)}")
ref=lambda r:(r["plain"]+r["plain2"])/2
sh("plain2 vs plain",[r["plain2"]-r["plain"] for r in R])
for k in ("shadow","rule2"): sh(k+" vs master",[r[k]-ref(r) for r in R])
sh("rule2 vs shadow",[r["rule2"]-r["shadow"] for r in R])
