"""Read-only playback of guided display frames. Not an integration checkpoint."""
from datetime import datetime
import gzip
import json
import re
from uuid import uuid4


def persist(root, lab, assessment=None):
    folder = root/'guided'
    folder.mkdir(exist_ok=True)
    uid = uuid4().hex
    meta = dict(uid=uid, key=lab.key, ms=lab.ms, inputs=lab.inputs,
                created=datetime.now().astimezone().isoformat(timespec='seconds'),
                state='completed' if assessment else 'interrupted')
    record = dict(meta=meta, scene=lab.scene, frames=lab.display, assessment=assessment)
    body = json.dumps(record, allow_nan=False, ensure_ascii=False, separators=(',',':'))
    with gzip.open(folder/(uid+'.json.gz'),'wt',encoding='utf8',compresslevel=2) as f:
        f.write(body)
    temp = folder/(uid+'.tmp')
    temp.write_text(json.dumps(meta), encoding='utf8')
    temp.rename(folder/(uid+'.json'))
    return uid


def recent(root):
    return dict(records=[json.loads(path.read_text(encoding='utf8'))
                         for path in sorted((root/'guided').glob('*.json'),
                                            key=lambda p:p.stat().st_mtime_ns, reverse=True)[:40]])


def playback(root, uid):
    if not re.fullmatch('[a-f0-9]{32}',uid):
        raise ValueError('Invalid recording')
    with gzip.open(root/'guided'/(uid+'.json.gz'),'rt',encoding='utf8') as f:
        return json.load(f)
