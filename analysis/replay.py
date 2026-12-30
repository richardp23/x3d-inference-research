from pathlib import Path
from collections import defaultdict
from statistics import median as med, mean
import csv,math,json
P=Path(__file__).resolve().parents[1]
D=P/'data'
def rows(name):return list(csv.DictReader((D/(name+'.csv')).open(encoding='utf-8-sig')))
def group(name,fields,n,first=0):
 g=defaultdict(list)
 for r in rows(name):g[tuple(r[k] for k in fields.split())].append(r)
 for L in g.values():
  assert sorted(int(x['rep']) for x in L)==list(range(first,first+n))
  assert all(0<float(x.get('ms',x.get('latency_ms')))<math.inf for x in L)
 return g
assert len(group('overnight','ccd cores requests window seq_len',3))==4320
assert len(group('../analysis/policy/observations','engine strategy ccd cores requests window microbatch seq_len',3))==2880
k=group('kv','run ccd length',5,1)
assert len(k)==2180
def pct(a,b):return 100*(1-b/a)
def pair(a,b,c,n):
 x,y=[k[i,c,str(n)] for i in [a,b]]
 assert len({r['input'] for r in x+y})==1
 assert len({r['saved_sha256'] for r in x+y if r['saved_sha256']})==1
 assert len({r['output'] for r in x+y})==1
 return pct(*[med(float(r['ms']) for r in s) for s in [x,y]])
assert len(rows('attention'))==192
for row in rows('attention'):
 v,n,_=row['source'].split('-')
 assert int(row['Bn'])==int(row['Cn'])==(int(n) if v=='variant' else math.ceil(int(n)/256)*256)
s=group('slice','ccd seq_len mode microbatch',3)
assert len(s)==130
f=group('factor','ccd seq_len mode exact_kv row_owner slice',3)
assert len(f)==128
def times(g,*args):return [float(r['latency_ms']) for r in g[tuple(map(str,args))]]
report={}
with (D/'effects.csv').open('w',newline='') as out:
 w=csv.writer(out);w.writerow('ccd length mb fused_ms full_ms reduction_pct low high slice_gain_pct sliced_vs_full_pct'.split())
 for c in 'VF':
  e=[pair('baseline','variant',c,n) for n in range(8,513)]
  ab=[(pair('A1','B1',c,n),pair('A2','B2',c,n)) for a,b,n in k if a=='A1' and b==c]
  report[c]=dict(kv_median=med(e),long=med(e[249:504]),aligned=[e[248],e[504]],AB=med(x for x,y in ab),BA=med(y for x,y in ab),balanced=med(list(map(mean,ab))),kv_losses=sum(x<0 for x in e))
  for n in (24,64,96,256,512):
   x=times(s,c,n,'fused',8)
   for b in (1,2,4,8):
    y,z,t=[times(s,c,n,m,b) for m in ['full_mb','win6_noslice','win6_slice']]
    w.writerow([c,n,b,med(x),med(y),pct(med(x),med(y)),pct(min(x),max(y)),pct(max(x),min(y)),pct(med(z),med(t)),pct(med(y),med(t))])
  for n in [24,512]:
   print(c,n,'factor both off MB2 vs fused',pct(*[med(times(f,c,n,m,0,0,0)) for m in ['fused','full_mb2']]))
a=rows('effects')
for r in a:
 if r['mb']=='1':print(*[round(float(v),3) if i else v for i,v in enumerate(r.values())])
for key in ('slice_gain_pct','sliced_vs_full_pct'):
 print(key,sum(float(x[key])>0 for x in a),mean(float(x[key]) for x in a))
print(report)
(D/'kv_summary.json').write_text(json.dumps(report,indent=2))
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
mpl.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,axes=plt.subplots(1,2,figsize=(7,3.05),sharey=True,layout='constrained')
for ax,c,title in zip(axes,'VF',['V-Cache CCD','Frequency CCD']):
 ax.axhline(0,color='#404040',lw=.85)
 for j,(b,col) in enumerate(zip('1248',['#006861','#c4521b','#384a98','#7c7281'])):
  rr=[r for r in a if r['ccd']==c and r['mb']==b]
  x=[i+(j-1.5)*.165 for i in range(5)]
  ax.vlines(x,[float(r['low']) for r in rr],[float(r['high']) for r in rr],color=col,lw=1)
  ax.scatter(x,[float(r['reduction_pct']) for r in rr],s=16,color=col,label='MB'+b,marker='osD^'[j])
 ax.set_xticks(range(5),[24,64,96,256,512]);ax.set_xlabel('Tokens per request');ax.set_title(title,loc='left',weight='bold')
 ax.grid(axis='y',alpha=.15)
axes[0].set_ylabel('Latency reduction vs patched fused (%)')
fig.legend(*axes[0].get_legend_handles_labels(),ncol=4,loc='outside lower center',frameon=False)
for ext in ('pdf','png'):fig.savefig(P/'paper'/('effects.'+ext),dpi=200,metadata={'CreationDate':None} if ext=='pdf' else {})
