"""Independent local station for C7 pre-transfer recovery trials."""
from pathlib import Path
import argparse
import re
from online import Recovery, verify, validate_design
from station import Station, worker, lab24, folder, PRESETS


class RecoveryStation(Station):
    script = Path(__file__).resolve()
    # Earlier polls need a different arbitration schedule.
    presets = {k:c for k,c in PRESETS.items() if c['lag'] >= 10}

    def cases(self, root):
        return [dict(c, recovery=True, archived=(folder(root,c)/'index.json').exists())
                for c in self.presets.values()]


def check(root):
    validate_design(root)
    verify(root)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('root', type=Path)
    ap.add_argument('--port', type=int, default=0)
    ap.add_argument('--job', nargs=2)
    args = ap.parse_args()
    root = args.root.resolve()
    if args.job:
        jid, key = args.job
        if not re.fullmatch('[0-9a-f]{16}', jid) or key not in RecoveryStation.presets:
            raise ValueError('Bad request')
        check(root)
        worker(root, jid, key, recovery=Recovery())
    else:
        lab24.serve(root, args.port, RecoveryStation, check)
