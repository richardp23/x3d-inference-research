"""Python 3.13 standard library. No model execution or fitting."""
import sys,csv,json,struct,math,statistics as st,itertools,collections
from pathlib import Path
if not __debug__:raise RuntimeError('Assertions required')
timed,probe,out=[Path(x) for x in sys.argv[1:]]
info=json.loads((timed/'manifest.json').read_text())
diag=json.loads((probe/'manifest.json').read_text())
def write(name,rows):
    with (out/name).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def fnv(buf):
    h=14695981039346656037
    for b in buf:h=((h^b)*1099511628211)&((1<<64)-1)
    return f'{h:016x}'
def read(d,n,size):
    b=(d/f'{n}.f32').read_bytes()
    assert len(b)==size*3072
    return [b[i:i+3072] for i in range(0,len(b),3072)]
def unit(b):
    v=struct.unpack('<768f',b)
    assert all(map(math.isfinite,v)) and abs(math.hypot(*v)-1)<1e-5
    return v
def compare(ref,test):
    x,y=unit(ref),unit(test)
    delta=[abs(i-j) for i,j in zip(x,y)]
    return dict(equal=int(ref==test),max_abs=max(delta),rmse=math.hypot(*delta)/math.sqrt(len(x)),
                relative_l2=math.hypot(*delta)/math.hypot(*x),cosine=1. if ref==test else min(1.,math.sumprod(x,y)/(math.hypot(*x)*math.hypot(*y))))
def samples(d,nlist,size):
    z=[x.split()[1:] for x in (d/'samples').read_text().splitlines() if x.startswith('SAMPLE ')]
    assert len(z)==2*len(nlist)
    for i,n in enumerate(nlist):
        v=read(d,n,size)
        h=[fnv(x) for x in v]
        for x in z[i*2:i*2+2]:
            assert x[3:]==h and float(x[1])>0 and math.isfinite(float(x[1])),(d,n)
        yield n,v,z[i*2:i*2+2]
ids={};dv={}
for run in diag['runs']:
    tag=run['name'];d=probe/tag
    for n,v,z in samples(d,run['ns'],run['size']):
        b=(d/f'{n}.ids').read_bytes()
        assert len(b)==run['size']*n*4 and all(x[2]==fnv(b) for x in z)
        ids[tag,n]=b;dv[tag,n]=v
        for x in v:unit(x)
ns=[24,128,512];actions=['base','fused','mb1']
assert sorted(r[3] for r in info['order'][::6])==sorted(map(list,itertools.permutations(ns)))
assert len(info['order'])==36
for c in 'VF':
    orders=[[a for i,k,a,_ in info['order'] if k==c and i==j] for j in range(6)]
    assert sorted(orders)==sorted(map(list,itertools.permutations(actions)))
raw=list(csv.DictReader((timed/'raw.csv').open()))
assert len(raw)==216
times={};vectors={};freq=set();p=0;last=0
for i,c,a,order in info['order']:
    d=timed/f'{i}{c}{a}'
    for snap in json.loads((d/'power.json').read_text()):freq.update(snap['current_mhz'] or [])
    err=(d/'err').read_text(errors='replace')
    if a=='mb1':assert err.count('micro_batches=8 k=1 cap=0 slice=0 full_mb=1')==9
    for n,v,z in samples(d,order,8):
        if a!='base':
            t=n if a=='mb1' else n*8
            assert err.count(f'GEMMA_EXACT_KV enabled=1 n_kv={t} n_tokens={t}\n')==(24 if a=='mb1' else 3)
        for j,x in enumerate(z):
            assert x[2]==fnv(ids['upstream',n])
            assert list(raw[p].values())==[str(i),c,a,str(n),str(j),*x]
            assert int(x[0])>last
            last=int(x[0]);p+=1
        times[i,c,n,a]=st.median(float(x[1]) for x in z)
        vectors[i,c,n,a]=v
assert p==216 and len(times)==108
blocks=[];errors=[];summary=[]
for c,n,(r,a) in itertools.product('VF',ns,[('base','mb1'),('base','fused'),('fused','mb1')]):
    key=dict(ccd=c,tokens=n,reference=r,action=a)
    pct=[]
    for i in range(6):
        x,y=[times[i,c,n,k] for k in (r,a)]
        pct.append(100*(1-y/x))
        blocks.append(dict(**key,block=i,ref_ms=x,action_ms=y,reduction_pct=pct[-1]))
        for j,(u,v) in enumerate(zip(vectors[i,c,n,r],vectors[i,c,n,a])):
            errors.append(dict(**key,block=i,seq=j,**compare(u,v)))
    avg=st.mean(pct);sd=st.stdev(pct)
    half=2.570581835636305*sd/math.sqrt(6) # Student t quantile .975, df=5
    summary.append(dict(**key,blocks=len(pct),mean_pct=avg,sd_pp=sd,lo95=avg-half,hi95=avg+half,
                        min_pct=min(pct),max_pct=max(pct),wins=sum(x>0 for x in pct)))
for n,a in itertools.product(ns,actions):
    assert all(vectors[i,c,n,a]==vectors[0,'V',n,a] for i in range(6) for c in 'VF'),(n,a)
for n in ns:assert vectors[0,'V',n,'base']==dv['upstream',n]
for k in ('k1','k8','k1_off'):assert ids[k,24]==ids['upstream',24]
assert b''.join(ids['single'+str(i),24] for i in range(8))==ids['upstream',24]
assert ids['peers_base',24]==ids['peers_mb1',24]
for i in range(8):
    s=slice(96*i,96*(i+1))
    assert (ids['peers_base',24][s]==ids['upstream',24][s])==(i==0)
singles=[dv['single'+str(i),24][0] for i in range(8)]
checks=[]
for k in ['upstream','k1','k8','k1_off','singletons','peers_base','peers_mb1']:
    vals=singles if k=='singletons' else dv[k,24]
    if k.startswith('peers'):vals=vals[:1]
    for a in ('base','mb1'):
        for j,b in enumerate(vals):checks.append(dict(reference=a,probe=k,seq=j,**compare(vectors[0,'V',24,a][j],b)))
        print(k,a,sum(x['equal'] for x in checks[-len(vals):]),'/',len(vals))
out.mkdir(parents=True)
for f,rows in [('summary',summary),('blocks',blocks),('errors',errors),('diagnostic',checks)]:write(f+'.csv',rows)
for s in summary:
    if s['reference']=='base':
        print(s['ccd'],s['tokens'],s['action'],*[round(s[k],3) for k in ['mean_pct','sd_pp','lo95','hi95','min_pct','max_pct']])
print('Windows readings MHz',sorted(freq))
for n in ns:
    for a in ('fused','mb1'):
        e=[x for x in errors if x['reference']=='base' and x['action']==a and x['tokens']==n and x['block']==0 and x['ccd']=='V']
        print(n,a,sum(x['equal'] for x in e),*[max(x[k] for x in e) for k in ('max_abs','rmse','relative_l2')],min(x['cosine'] for x in e))
