"""Verify the received package before making local edits."""
from pathlib import Path
import hashlib
root=Path(__file__).resolve().parents[1]
fail=[]
for line in (root/'MANIFEST.sha256').read_text(encoding='utf-8').splitlines():
    expected,name=line.split('  ',1)
    p=root/name
    if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=expected:fail.append(name)
if fail:raise SystemExit('Missing/changed files: '+repr(fail))
print('Package checksum verification passed')
