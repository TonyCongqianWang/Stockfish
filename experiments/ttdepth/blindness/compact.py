"""compact.py FILES: counts, then one line per usable position:
N sys gap ply B-hits C-hits good:searches,refutations,broken others(at least 2 searches):moves,searches,refutations,broken"""
import json,sys
R=[json.loads(l) for f in sys.argv[1:] for l in open(f)]
S=[r for r in R if 'sys' in r]
for r in R:
    if any(' ' in m for m in r.get('V',{})):r.clear();r.update(N=0,A=['x'],bad=1)   # move list bug before the parser fix
B=sum('bad' in r for r in R);R=[r for r in R if 'bad' not in r];S=[r for r in R if 'sys' in r]
print('# dropped',B)
print('#',R[0]['N'],'pos',len(R),'dis',sum(len(set(r['A']))>1 for r in R),'win',sum('good' in r and 'sys' not in r for r in R),'syschk',len(S),'sysmiss',sum(r.get('good',r['A'][0])!=r['A'][0] for r in S))
for r in R:
    if 'arms' in r:
        v=sorted((x for x in r['V'].values() if x is not None),reverse=True);print('T',r['N']//1000,v[0]-v[1],*(''.join(str(int(b==r['good'])) for b in r['arms'][a]) for a in 'UKTHA'))
    if 'C' not in r:continue
    v=sorted((x for x in r['V'].values() if x is not None),reverse=True);g=r['good'];h=lambda q:''.join(str(int(b==g)) for b in q);O=[o for o in r['p1']['others'] if o[0]>1]
    print(r['N']//1000,r.get('sys',0),v[0]-v[1],len(r['pos'].split(' moves ')[-1].split()),h(r['B']),h(r['C']),','.join(map(str,r['p1']['good'])),','.join(map(str,[len(O)]+[sum(o[i] for o in O) for i in range(3)])))
