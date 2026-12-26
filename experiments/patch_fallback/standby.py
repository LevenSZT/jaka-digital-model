"""C7 offline, pre-queued open-loop descent. No data from the current trial."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'patch_station'))
from station_cases import PRESETS, validate
from live import run, END
from incremental import original

# Negative mean XY landing bias rounded to whole mm, three v28 uncorrected
# material/start references. Fixed for every case, including held-out pairs.
OFFSET = (-3., -2.)
FAULTS = ('late_P', 'loss_P', 'reorder_P', 'overrun_P', 'center_D')


def standby(shift):
    return OFFSET, original(shift, END//1000, OFFSET)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('station', type=Path)
    ap.add_argument('keys', nargs='+', choices=list(PRESETS))
    args = ap.parse_args()
    for key in args.keys:
        c = PRESETS[key]
        validate(args.station, c)
        run(args.out.resolve(), args.station.resolve(), c, {}, standby=standby(c['shift']))
