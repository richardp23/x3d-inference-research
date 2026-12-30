"""Check archive integrity only, without running analysis or inference."""
from pathlib import Path
import hashlib
root=Path(__file__).resolve().parent
records=(root/'SHA256SUMS').read_text(encoding='utf-8').splitlines()
for record in records:
    expected,name=record.split('  ',1)
    path=(root/name).resolve()
    if not path.is_relative_to(root) or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        raise SystemExit('Missing or changed file: '+name)
print('Verified',len(records),'files against SHA256SUMS.')

