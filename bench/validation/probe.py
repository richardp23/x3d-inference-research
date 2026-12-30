"""Correctness only. Derive a driver with prompt offset and token capture, keeping context fixed."""
from run import here, sha, settings, masks
from pathlib import Path
import sys, os, subprocess, json, shutil

def main(root,model,timed,out):
    manifest=json.loads((timed/'manifest.json').read_text())
    omp=Path(os.environ['SystemRoot'])/'System32/libomp140.x86_64.dll'
    assert sha(omp)==manifest['omp'] and sha(model)==manifest['model']
    original=here.parent/'warm.cpp'
    assert sha(original)==manifest['sources']['warm.cpp']
    src=original.read_text()
    for before,after,count in [
        ('512 * sequences;', '512 * 8;', 1),
        ('sequences < 4 ? 4 : sequences;', '8;',1),
        ('const bool probe_peers =','const unsigned offset = std::stoul(std::getenv("PROMPT_OFFSET"));\n    require(offset <= 8 - sequences, "offset");\n    const bool probe_peers =',1),
        ('texts[seq]', 'texts[seq+offset]',2),
        ('const auto sequence_hash =', '''const auto idpath = fs::path(argv[8]) / (std::to_string(length) + ".ids");
            FILE *idfile = nullptr;
            require(_wfopen_s(&idfile,idpath.c_str(),seq ? L"ab" : L"wb")==0,"open ids");
            require(fwrite(ids.data(),1,bytes,idfile)==bytes && fclose(idfile)==0,"save ids");
            const auto sequence_hash =''',1)]:
        assert src.count(before)==count,before
        src=src.replace(before,after)
    out.mkdir(parents=True)
    (out/'probe.cpp').write_text('#include <cstdlib>\n'+src)
    base=root/'base'
    cmd=[shutil.which('clang++'),'-std=c++17','-march=znver5','-O3','-DNDEBUG','-I',str(base/'include'),'-I',str(base/'ggml/include'),'probe.cpp',*[str(base/'b'/p) for p in ('src/llama.lib','ggml/src/ggml-cpu.lib','ggml/src/ggml-base.lib')],'-o','probe.exe']
    subprocess.run(cmd,cwd=out,check=True)
    meta=dict(compile=cmd,compiler=subprocess.check_output([cmd[0],'--version'],text=True),driver=sha(out/'probe.exe'),src=sha(out/'probe.cpp'),script=sha(Path(__file__)),runs=[])
    def launch(name,a='base',size=8,offset=0,extra=None,ns=(24,)):
        build='base' if a=='base' else 'patched'
        b=root/build/'b/bin'
        env=settings(a)
        if extra:env.update(extra)
        env['PROMPT_OFFSET']=str(offset)
        d=out/name;d.mkdir()
        args=[out/'probe.exe',model,masks['V'],'8',str(size),b,omp,out/'stop',d]
        payload=''.join(f'{n} 1 2\n' for n in ns).encode()
        with (d/'err').open('xb') as e:
            r=subprocess.run(args,cwd=b,env=env,input=payload,stdout=subprocess.PIPE,stderr=e,timeout=45)
        (d/'samples').write_bytes(r.stdout);r.check_returncode()
        assert r.stdout.count(b'SAMPLE ')==len(ns)*2
        meta['runs'].append(dict(name=name,build=build,offset=offset,size=size,ns=ns,flags={k:v for k,v in env.items() if k.startswith(('X3D_','LLAMA_','GGML_'))}))
        (out/'manifest.json').write_text(json.dumps(meta,indent=2))
    for build in ('base','patched'):
        for f,h in manifest[build].items():assert sha(root/build/'b/bin'/f)==h
    launch('upstream',ns=(24,128,512))
    for i in range(8):launch('single'+str(i),size=1,offset=i)
    launch('k1','mb1')
    launch('k8','mb1',extra={'LLAMA_GEMMA_EMBED_MICROBATCH':'8'})
    launch('k1_off','mb1',extra={'LLAMA_GEMMA_EXACT_KV':'0','GGML_LLAMAFILE_BF16_ROW_OWNER':'0'})
    for a in ['base','mb1']:launch('peers_'+a,a,extra={'X3D_SWEEP_PROBE_PEERS':'1'})
    print('Diagnostic launches',len(meta['runs']))
if __name__=='__main__':
    if not __debug__:raise RuntimeError("Assertions required")
    main(*(Path(a).resolve() for a in sys.argv[1:]))
