"""ana_shift.py: shiftlora.py's runs, paired over requests (95 % bootstrap)."""
import json,glob,random,collections,statistics as st
R={}
for f in glob.glob('/mnt/work/dev_patel/lora_research/specdecode/probe/icml/shiftlora/*_r32_s?.json'):
    d=json.load(open(f)); R[d['arm'],d['lr'],d['seed']]=d
def per(d):
    c=collections.defaultdict(lambda:[0,0,0])
    for s,i,p0,p1,a,b,_ in d['res']: x=c[i]; x[0]+=a; x[1]+=b; x[2]=s
    return c
t=lambda c,ks:sum(c[k][0] for k in ks)/sum(c[k][1] for k in ks)
P={k:per(d) for k,d in R.items()}; o=P['once',1e-3,0]; ks=list(o); rng=random.Random(0)
print('once %.4f'%t(o,ks))
for lr in (3e-4,1e-3,3e-3):
    for a in ('shared','own','ownp','both'):
        v=[P[a,lr,s] for s in (0,1,2)]; T=[t(c,ks) for c in v]
        print(lr,a,'mean %.3f (%+.2f%% vs once)'%(st.mean(T),100*(st.mean(T)/t(o,ks)-1)),'stages',['%.3f'%st.mean(t(c,[k for k in c if c[k][2]==s]) for c in v) for s in range(5)])
def cmp(a,la,b,lb):
    out=[]
    for s in (0,1,2):
        A,B=P[a,la,s],P[b,lb,s]; d=sorted(100*(t(A,z)/t(B,z)-1) for z in (rng.choices(ks,k=len(ks)) for _ in range(1000))); out.append('%+.2f [%.2f, %.2f]'%(100*(t(A,ks)/t(B,ks)-1),d[25],d[974]))
    print(a,la,'vs',b,lb,out)
for lr in (3e-4,1e-3,3e-3):
    for a in ('own','ownp','both'): cmp(a,lr,'shared',lr)
cmp('ownp',3e-3,'shared',1e-3)
