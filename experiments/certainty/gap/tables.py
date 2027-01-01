import numpy as np
C="g depth high margin ev node ttm child pv cv imp pr streak dv dd pc ok n".split()
def load(k): 
    a=np.vstack([np.loadtxt(f"{k}{i}",dtype=np.int64) for i in range(4)]); return {c:a[:,j] for j,c in enumerate(C)}
def row(d,m,name):
    if m.sum()<200: return
    e=1-d["ok"][m].mean(); n=d["n"][m]; print(f"{name:34s} n={m.sum():8d} wrong {100*e:5.1f}%  nodes/search {n.mean():8.1f}  nodes saved per error {n.sum()/max(1,(d['ok'][m]==0).sum()):9.0f}")
if __name__=="__main__":
  for k in("lo","hi"):
    d=load(k); print("=====",k)
    for g in(1,2,3,4): row(d,d["g"]==g,f"short by {g}")
    g=(d["g"]<=2); 
    print("-- short by 1-2")
    for lo,hi in((0,20),(20,50),(50,100),(100,200),(200,400),(400,99999)): row(d,g&(d["margin"]>=lo)&(d["margin"]<hi),f"margin {lo}-{hi}")
    for lo,hi in((-9998,-100),(-100,0),(0,100),(100,300),(300,9998),(9999,10000)): row(d,g&(d["ev"]>=lo)&(d["ev"]<hi),f"eval on same side by {lo}..{hi}")
    for s in(-1,0,1,2,4): row(d,g&(d["streak"]==s),f"streak {s}")
    row(d,g&(d["streak"]>=5),"streak 5+")
    for c in(-1,0,1): row(d,g&(d["child"]==c),f"child entry agrees {c}")
    for c in(0,1): row(d,g&(d["high"]==c),f"fail high {c}"); row(d,g&(d["node"]==c),f"expected node type {c}")
    for lo,hi in((1,4),(4,7),(7,10),(10,15),(15,40)): row(d,g&(d["depth"]>=lo)&(d["depth"]<hi),f"depth {lo}-{hi-1}")
