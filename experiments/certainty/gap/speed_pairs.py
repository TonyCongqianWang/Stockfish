"""speed_pairs.py NODES REPS REF1,REF2 ENGINE...: user time per node against the mean of two builds of the reference, one process at a time."""
import subprocess,re,math,sys,random,os
N,reps,ref=sys.argv[1],int(sys.argv[2]),sys.argv[3].split(","); E=ref+sys.argv[4:]; D=os.environ["POSDIR"]; fs=sorted(f for f in os.listdir(D) if re.fullmatch(r"c\d\d",f)); R=[]; random.seed(1)
def run(k,f):
    p=subprocess.Popen([k+"/src/stockfish"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True); p.stdin.write(f"bench 16 1 {N} {D}/{f} nodes\nquit\n"); p.stdin.close(); o=p.stdout.read()
    u=os.wait4(p.pid,0)[2]; p.returncode=0; return math.log(int(re.search(r"Nodes searched\s+: (\d+)",o)[1])/u.ru_utime)
for _ in range(reps):
    for f in fs:
        ks=E[:]; random.shuffle(ks); R.append({k:run(k,f) for k in ks})
def sh(n,x):
    x=sorted(x); c=len(x)//10; t=x[c:len(x)-c]; m=sum(t)/len(t); s=(sum((y-m)**2 for y in t)/(len(t)-1)/len(t))**.5; print(f"{n:24s} {100*m:+.2f}% +- {220*s:.2f}%  (10% trimmed each side, n={len(x)})")
sh(f"{ref[1]} vs {ref[0]}",[r[ref[1]]-r[ref[0]] for r in R])
for k in E[2:]: sh(k+" vs master",[r[k]-(r[ref[0]]+r[ref[1]])/2 for r in R])
