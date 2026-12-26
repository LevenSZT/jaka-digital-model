"""Prepare a separate stage 29 station. Keep all stage 28 data read-only."""
import argparse
from pathlib import Path
import re
import shutil

from standby import standby, OFFSET, PRESETS, validate
from station import Station, lab24, worker
from station_cases import digest, dump, read, folder, reference


class BackupStation(Station):
    script = Path(__file__).resolve()

    def cases(self, root):
        return [dict(item, standby=True) for item in super().cases(root)]


def prepare(root, source):
    if root.resolve() == source.resolve():
        raise ValueError('Select a separate output directory')
    hashes = read(source/'manifest.json')['files']
    root.mkdir(exist_ok=True, parents=True)
    for k in ('center_P', 'novel1_P', 'novel2_P'):
        validate(source, PRESETS[k])
        c = reference(PRESETS[k])
        shutil.copytree(folder(source, c), folder(root, c))
    shutil.copytree(source/'models', root/'models')
    shutil.copyfile(source/'protocol.json', root/'protocol.json')
    inputs = {}
    for name in ('models', 'records/g9u100_F', 'records/novel1_F', 'records/novel2_F', 'protocol.json'):
        path = root/name
        for f in ([path] if path.is_file() else path.rglob('*')):
            if f.is_file():
                rel = f.relative_to(root).as_posix()
                inputs[rel] = hashes[rel]
    dump(root/'standby.json', dict(offset_mm=OFFSET, wait_ms=20, inputs=inputs))
    verify(root)


def verify(root):
    cfg = read(root/'standby.json')
    if cfg['offset_mm'] != list(OFFSET) or cfg['wait_ms'] != 20 or not cfg['inputs']:
        raise ValueError('Changed backup protocol')
    if any(digest(root/p) != h for p, h in cfg['inputs'].items()):
        raise ValueError('Changed reference data')
    validate(root, PRESETS['center_P'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('--port', type=int, default=0)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--prepare', type=Path)
    mode.add_argument('--job', nargs=2)
    args = ap.parse_args()
    root = args.out.resolve()
    if args.prepare:
        prepare(root, args.prepare.resolve())
    elif args.job:
        jid, key = args.job
        if not re.fullmatch('[0-9a-f]{16}', jid) or key not in PRESETS:
            raise ValueError('Bad request')
        verify(root)
        worker(root, jid, key, standby=standby(PRESETS[key]['shift']))
    else:
        lab24.serve(root, args.port, BackupStation, verify)
