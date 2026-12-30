"""Verify saved outputs and every sequence hash. Input is a control.py result directory."""
import csv,math,sys,struct,hashlib
from pathlib import Path
from statistics import median
d=Path(sys.argv[1])
raw=list(csv.DictReader((d/'raw.csv').open()))
assert len(raw)==48
with (d/'contrasts.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow('block ccd length reference action ref_ms action_ms reduction_pct byte_equal max_abs min_cosine'.split())
 for b in '01':
  for c in 'VF':
   for n in ['24','512']:
    z=[x for x in raw if x['block']==b and x['ccd']==c and x['length']==n]
    assert len(z)==6 and len({r['input'] for r in z})==1
    def fetch(a):
     rows=[r for r in z if r['action']==a]
     assert sorted(x['rep'] for x in rows)==['0','1']
     assert all(rows[0][f'h{i}']==rows[1][f'h{i}'] for i in range(8))
     ms=median(float(x['ms']) for x in rows)
     p=(d/(b+c+a)/(n+'.f32')).read_bytes()
     assert len(p)==8*3072
     return ms,[p[j:j+3072] for j in range(0,len(p),3072)]
    for ref,a in [('base','fused'),('base','mb1'),('fused','mb1')]:
     x,u=fetch(ref);y,v=fetch(a)
     err=[];cos=[]
     for i,j in zip(u,v):
      h,g=[struct.unpack('<768f',s) for s in [i,j]]
      assert all(abs(math.hypot(*s)-1)<1e-5 for s in [h,g])
      err.append(max(abs(l-r) for l,r in zip(h,g)))
      cos.append(math.sumprod(h,g)/(math.hypot(*h)*math.hypot(*g)))
     w.writerow([b,c,n,ref,a,x,y,100*(1-y/x),sum(i==j for i,j in zip(u,v)),max(err),min(1,min(cos))])
