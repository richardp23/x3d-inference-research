"""Record a new local binary identity for a separate replication. Does not run inference."""
import hashlib,json,os,sys,tarfile
from pathlib import Path
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
if __name__=='__main__':
    pair,model,out=map(Path,sys.argv[1:])
    root=Path(__file__).resolve().parent
    old=json.loads((root/'validation/pilot-manifest.json').read_text())
    ref=json.loads((root/'validation/timed/manifest.json').read_text())
    with tarfile.open(pair/'src.tar') as t:
        if t.pax_headers.get('comment')!=ref['revision']:raise ValueError('Unexpected llama.cpp archive revision')
    if sha(model)!=old['model']:raise ValueError('Unexpected model')
    for name,digest in ref['sources'].items():
        where=root/'bench'/('validation' if name=='run.py' else '')/name
        if sha(where)!=digest:raise ValueError('Source mismatch: '+name)
    info={'kind':'local replication, independently built','revision':ref['revision'],'model':old['model'],
          'omp':sha(Path(os.environ['SystemRoot'])/'System32/libomp140.x86_64.dll')}
    for variant in ('base','patched'):
        info[variant]={f:sha(pair/variant/'b/bin'/f) for f in old[variant]}
    if info['base']['warm.exe']!=info['patched']['warm.exe'] or info['base']['llama.dll']==info['patched']['llama.dll']:
        raise ValueError('Pair requires one driver and different llama libraries')
    with out.open('x') as output:json.dump(info,output,indent=2)
    print('Recorded local hashes only. Review the build provenance separately.')

