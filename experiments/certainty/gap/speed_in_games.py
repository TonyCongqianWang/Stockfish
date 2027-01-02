import re,sys,collections,math
for f in sys.argv[1:]:
    D=collections.defaultdict(lambda:{"new":[0,0,0],"base":[0,0,0]})
    for g in re.split(r'(?=\[Event )',open(f).read())[1:]:
        t=dict(re.findall(r'\[(\w+) "(.*?)"\]',g))
        for i,(tm,n) in enumerate(re.findall(r'\{[^}]*?/\d+ ([\d.]+)s,[^}]*?n=(\d+)',g)):
            x=D[t["FEN"]][(t["White"],t["Black"])[(i+(t["FEN"].split()[1]=="b"))%2]]; x[0]+=float(tm); x[1]+=int(n); x[2]+=1
    for nm,a,b in (("nodes/s",1,0),("nodes/move",1,2),("time/move",0,2)):
        v=[100*math.log(d["new"][a]/d["new"][b]*d["base"][b]/d["base"][a]) for d in D.values()]; m=sum(v)/len(v); print(f.split("/")[-1],nm,"%+.2f%% +- %.2f"%(m,1.96*(sum((y-m)**2 for y in v)/len(v)/(len(v)-1))**.5),len(v))
