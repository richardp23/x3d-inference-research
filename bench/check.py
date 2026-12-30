"""Small all-sequence correctness probe. Windows, historical Zen 5 topology only."""
from pathlib import Path
import sys,os,subprocess,hashlib,json,struct,math
b,m,o=[Path(p).resolve() for p in sys.argv[1:]]
o.mkdir(parents=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
files=[m,*[b/n for n in ('warm.exe','llama.dll','ggml-base.dll','ggml.dll','ggml-cpu.dll')],Path(os.environ['SystemRoot'])/'System32/libomp140.x86_64.dll']
dig={p.name:sha(p) for p in files}
if dig[m.name].upper()!='68BAE29D62FB8C7D23E98D21FD4662753DDD636E6B62B8A70DFE059A9844F216':raise ValueError('model')
(o/'build.json').write_text(json.dumps(dig,indent=2))
base={k:v for k,v in os.environ.items() if not k.startswith(('LLAMA_','GGML_','X3D_'))}
for c,mask in [('V','0x5555'),('F','0x55550000')]:
 for a in ['fused','mb1']:
  d=o/(c+a);d.mkdir()
  env=dict(base,LLAMA_GEMMA_EXACT_KV='1',GGML_LLAMAFILE_BF16_ROW_OWNER='1',LLAMA_GEMMA_EMBED_MICROBATCH='8' if a=='fused' else '1')
  if a=='mb1':env['LLAMA_GEMMA_EMBED_FULL_MB']='1'
  with (d/'err').open('wb') as e:
   p=subprocess.run([files[1],m,mask,'8','8',b,files[-1],o/'stop',d],env=env,cwd=b,input=b'24 2 2\n512 2 2\n',stdout=subprocess.PIPE,stderr=e,timeout=60)
  (d/'samples').write_bytes(p.stdout);p.check_returncode()
  rows=[x.split() for x in p.stdout.decode().splitlines() if x.startswith('SAMPLE')]
  assert len(rows)==4 and all(len(x)==12 for x in rows)
  if a=='fused':ref=rows
  else:
   for n,i in [(24,0),(512,2)]:
    assert len({x[3] for x in ref[i:i+2]+rows[i:i+2]})==1
    def get(folder):
     raw=(folder/f'{n}.f32').read_bytes()
     v=struct.unpack('<6144f',raw)
     assert all(map(math.isfinite,v))
     return raw,v
    x,u=get(o/(c+'fused'));y,v=get(d)
    print(c,n,'equal vectors',sum(x[j:j+3072]==y[j:j+3072] for j in range(0,len(x),3072)),'max abs',max(abs(l-r) for l,r in zip(u,v)),'stable',all(z[i][4:]==z[i+1][4:] for z in (ref,rows)),flush=True)
