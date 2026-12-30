"""Windows single-group smoke test. No system settings changed. Run without -O."""
from pathlib import Path
from ctypes import windll,create_string_buffer,byref,c_uint32
from statistics import median
import hashlib,struct,json,os,sys,subprocess,platform,csv,math
root,model,out=[Path(p).resolve() for p in sys.argv[1:]]
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def topology():
 n=c_uint32()
 fn=windll.kernel32.GetLogicalProcessorInformation
 fn(None,byref(n))
 buf=create_string_buffer(n.value)
 assert fn(buf,byref(n)) and struct.calcsize('P')==8
 return [(hex(mask),level,size//2**20) for mask,rel,level,size in struct.iter_unpack('<QI4xB3xI8x',buf.raw) if rel==2 and level==3]
top=topology()
print(top,flush=True)
assert sorted(top)==sorted([('0xffff',3,96),('0xffff0000',3,32)])
omp=Path(os.environ['SystemRoot'])/'System32/libomp140.x86_64.dll'
info=dict(os=platform.platform(),l3=top,model=sha(model),omp=sha(omp))
assert info['model']=='68bae29d62fb8c7d23e98d21fd4662753ddd636e6b62b8a70dfe059a9844f216'
for name in ['base','patched']:
 b=root/name/'b/bin'
 info[name]={f:sha(b/f) for f in ['warm.exe','llama.dll','ggml.dll','ggml-cpu.dll','ggml-base.dll']}
assert info['base']['warm.exe']==info['patched']['warm.exe']
out.mkdir(parents=True)
(out/'manifest.json').write_text(json.dumps(info,indent=2))
base={k:v for k,v in os.environ.items() if not k.startswith(('LLAMA_','GGML_','X3D_'))}
plan=[(c,a) for c in 'VF' for a in ['base','fused','mb1']]
with (out/'raw.csv').open('w',newline='') as fp:
 w=csv.writer(fp);w.writerow('block ccd action length rep time100ns ms input h0 h1 h2 h3 h4 h5 h6 h7'.split())
 for block,steps in enumerate((plan,plan[::-1])):
  for c,a in steps:
   mask={'V':'0x5555','F':'0x55550000'}[c]
   b=root/('base' if a=='base' else 'patched')/'b/bin'
   env=base.copy()
   if a!='base':env.update(LLAMA_GEMMA_EXACT_KV='1',GGML_LLAMAFILE_BF16_ROW_OWNER='1',LLAMA_GEMMA_EMBED_MICROBATCH='8' if a=='fused' else '1')
   if a=='mb1':env['LLAMA_GEMMA_EMBED_FULL_MB']='1'
   d=out/f'{block}{c}{a}';d.mkdir()
   with (d/'err').open('wb') as err:
    r=subprocess.run([b/'warm.exe',model,mask,'8','8',b,omp,out/'stop',d],cwd=b,env=env,input=b'24 1 2\n512 1 2\n',stdout=subprocess.PIPE,stderr=err,timeout=60)
   (d/'samples').write_bytes(r.stdout);r.check_returncode()
   rows=[x.split()[1:] for x in r.stdout.decode().splitlines() if x.startswith('SAMPLE ')]
   assert len(rows)==4 and all(len(x)==11 for x in rows)
   for i,x in enumerate(rows):w.writerow([block,c,a,[24,512][i//2],i%2,*x])
   fp.flush()
   print(block,c,a,rows[2][1],flush=True)
