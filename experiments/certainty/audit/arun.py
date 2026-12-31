import subprocess,sys,os
eng,out,lo,hi,step,nodes=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]),sys.argv[6]
L=[l.rstrip() for l in open(os.environ.get('POS','pos6.txt'))]
e=dict(os.environ,SF_AUDIT=out+'.tmp')
p=subprocess.Popen([eng],stdin=-1,stdout=-1,stderr=subprocess.DEVNULL,text=True,bufsize=1,env=e)
p.stdin.write('setoption name Hash value 16\n')
F=open(out,'a')
for i in range(lo,min(hi,len(L)),step):
    if os.path.exists(out+'.tmp'):os.truncate(out+'.tmp',0)
    p.stdin.write(f'ucinewgame\n{L[i]}\ngo nodes {nodes}\n');p.stdin.flush()
    for l in p.stdout:
        if l.startswith('bestmove'):break
    F.write(f'P {i}\n'+(open(out+'.tmp').read() if os.path.exists(out+'.tmp') else ''));F.flush()
