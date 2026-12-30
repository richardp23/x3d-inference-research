"""Extension of ../control.py. Run with the archived pair, model, fresh directory, pilot manifest."""
from pathlib import Path
import csv, json, sys, subprocess, os, hashlib, struct, platform, ctypes, random, itertools, shutil, time
from ctypes import windll,create_string_buffer,byref,c_uint32
if not __debug__: raise RuntimeError("Assertions required")
here=Path(__file__).resolve().parent
masks={'V':'0x5555','F':'0x55550000'}
actions=('base','fused','mb1')
lengths=(24,128,512)
rev='08c00f2becc85024ef5cb4d705e402bf9a65b0a0'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def topology():
 n=c_uint32()
 fn=windll.kernel32.GetLogicalProcessorInformation
 fn(None,byref(n))
 buf=create_string_buffer(n.value)
 assert fn(buf,byref(n)) and struct.calcsize('P')==8
 return [(hex(mask),level,size//2**20) for mask,rel,level,size in struct.iter_unpack('<QI4xB3xI8x',buf.raw) if rel==2 and level==3]

def clock():
    # Windows PROCESSOR_POWER_INFORMATION, outside timed region. Not effective core clocks.
    data=(c_uint32*(32*6))()
    code=windll.powrprof.CallNtPowerInformation(11,None,0,byref(data),ctypes.sizeof(data))
    return dict(code=code,utc_ns=time.time_ns(),current_mhz=list(data)[2::6] if not code else None)

def plan():
    rng=random.Random(7529950)
    orders={c:list(itertools.permutations(actions)) for c in masks}
    sizes=list(itertools.permutations(lengths))
    starts=['VF','FV']*3
    for x in [*orders.values(),sizes,starts]:rng.shuffle(x)
    return [(i,c,a,sizes[i]) for i in range(6) for c in starts[i] for a in orders[c][i]]

def settings(a):
    env={k:v for k,v in os.environ.items() if not k.startswith(('LLAMA_','GGML_','X3D_','OMP_','KMP_'))}
    if a!='base':env.update(LLAMA_GEMMA_EXACT_KV='1',GGML_LLAMAFILE_BF16_ROW_OWNER='1',LLAMA_GEMMA_EMBED_MICROBATCH='8' if a=='fused' else '1')
    if a=='mb1':env['LLAMA_GEMMA_EMBED_FULL_MB']='1'
    return env

def main(root,model,out,pilot):
    import tarfile,winreg
    assert sorted(topology())==[('0xffff',3,96),('0xffff0000',3,32)]
    with tarfile.open(root/'src.tar') as t:assert t.pax_headers['comment']==rev
    omp=Path(os.environ['SystemRoot'])/'System32/libomp140.x86_64.dll'
    old=json.loads(pilot.read_text())
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
        cpu=winreg.QueryValueEx(key,'ProcessorNameString')[0]
    assert '9950X3D' in cpu and os.cpu_count()==32
    info=dict(cpu=cpu,os=platform.platform(),python=sys.version,l3=topology(),masks=masks,model=sha(model),omp=sha(omp),
              revision=rev,archive=sha(root/'src.tar'),order=plan(),warmups=1,repeats=2,threads=8,requests=8,
              sources={p.name:sha(p) for p in [Path(__file__),*[here.parent/n for n in ['warm.cpp','build.ps1','research.patch']]]},
              primary='512 and 24, 100*(1-median mb1/median base), per CCD. Mean and marginal t95 across six fresh blocks. 128 exploratory.',
              power=subprocess.check_output(['powercfg','/getactivescheme']).decode(errors='replace'))
    for name in ['base','patched']:
        info[name]={f:sha(root/name/'b/bin'/f) for f in old[name]}
    for k in ['model','omp','base','patched']:assert info[k]==old[k],k
    out.mkdir(parents=True)
    (out/'manifest.json').write_text(json.dumps(info,indent=2))
    for name in ['base','patched']:
        b=root/name/'b'
        for p in [b/'CMakeCache.txt',b/'compile_commands.json',*b.glob('CMakeFiles/*/CMake*Compiler.cmake')]:
            shutil.copyfile(p,out/(name+'-'+p.name))
    with (out/'raw.csv').open('x',newline='') as fp:
        w=csv.writer(fp);w.writerow('block ccd action length rep time100ns ms input h0 h1 h2 h3 h4 h5 h6 h7'.split())
        for i,c,a,ns in info['order']:
            d=out/f'{i}{c}{a}';d.mkdir()
            b=root/('base' if a=='base' else 'patched')/'b/bin'
            payload=''.join(f'{n} 1 2\n' for n in ns).encode()
            with (d/'err').open('xb') as e:
                before=clock()
                r=subprocess.run([b/'warm.exe',model,masks[c],'8','8',b,omp,out/'stop',d],cwd=b,env=settings(a),input=payload,stdout=subprocess.PIPE,stderr=e,timeout=90)
                (d/'power.json').write_text(json.dumps([before,clock()]))
            (d/'samples').write_bytes(r.stdout);r.check_returncode()
            rows=[x.split()[1:] for x in r.stdout.decode().splitlines() if x.startswith('SAMPLE ')]
            assert len(rows)==6 and all(len(x)==11 for x in rows)
            for j,x in enumerate(rows):w.writerow([i,c,a,ns[j//2],j%2,*x])
            fp.flush()
    print('Finished',len(info['order']),'process launches')

if __name__=='__main__':main(*(Path(x).resolve() for x in sys.argv[1:]))
