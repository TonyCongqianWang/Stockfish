import glob,numpy as np,collections
KN='RAZ RFP NMP PCUT SPC LMP CFUT CSEE HIST FUT QSEE LMR+1 LMRfull TTcut NodeLow NodeHigh'.split()
FN='kind p ply rd depth nd d r mc cut pv ttpv impr inchk cap chk hist corr se ev best tthit ttd ttb ttv ttm ttcap V sediff prior cutcnt corrdelta npm cd cv cb used cse'.split()
def load(pats,maxl=None):
    X=[];pos=[];flip=[];cost=[];T=[];lv={}
    pi=-1
    for f in sum([sorted(q for q in glob.glob(p) if not q.endswith('.tmp')) for p in pats],[]):
        E={};V={};L=collections.defaultdict(dict);cur=None
        def flush():
            for i,e in E.items():
                if i not in V or len(e)!=len(FN):continue
                n=len(X);X.append(e);pos.append(cur);flip.append(V[i][0]);cost.append(V[i][1]);T.append(V[i][2:])
                if V[i][0] and i in L:lv[n]=L[i]
        for l in open(f):
            t=l.split()
            if not t:continue
            if t[0]=='P':flush();E={};V={};L=collections.defaultdict(dict);cur=int(t[1])
            elif t[0]=='E' and len(t)==len(FN)+2:E[int(t[1])]=[float(x) for x in t[2:]]
            elif t[0]=='V' and len(t)==7:V[int(t[1])]=(int(t[2]),int(t[3]),int(t[4]),int(t[5]),int(t[6]))
            elif t[0]=='L' and len(t)==12:L[int(t[2])][int(t[1]),int(t[3])]=(int(t[5]),int(t[6]),int(t[9]),int(t[7]),int(t[4]),int(t[10]),int(t[11]),int(t[8]))
        flush()
    return np.array(X),np.array(pos),np.array(flip),np.array(cost,float),np.array(T),lv
