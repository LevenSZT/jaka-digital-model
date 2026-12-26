"""Stage 30 offline C7 experiment. Fail closed on stale or missing pre-transfer evidence."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'patch_fallback'))
from standby import OFFSET, PRESETS, FAULTS
from candidate import SECOND
from packets import BOUNDARY, STEP, END, packets, noisy
from live import dispatch, outcome

# Use the last complete packet strictly BEFORE transfer ends. All fault
# profiles get the same -5 ms window. No substitution of an older observation.
POLL = END - STEP
SEQ = BOUNDARY - 1
LIMIT = 3.30
BASE = (0., 0.)
SEEDS = tuple(range(3001, 3021))
# Single-variable changes around the stage 29 center, not used for calibration.
SPECS = {'M1': (.785, 1.1), 'M2': (.805, 1.1), 'M3': (.815, 1.1),
         'M4': (.835, 1.1), 'X1': (.80, .99), 'X2': (.80, 1.21)}
MOVES = {'base': BASE, 'fixed': OFFSET, 'strong': SECOND}


def received(stream):
    valid = [p for p in stream if p['arrival'] is not None and p['arrival'] <= POLL
             and p['seq'] == SEQ and p['stamp'] == -STEP and p['boundary'] is False
             and p['stamp'] <= p['arrival']]
    return valid[0] if len(valid) == 1 else None


def decide(observed):
    if observed.shape != (400,14) or not np.isfinite(observed).all():
        raise ValueError('Bad 40 ms observation')
    tail = observed[-100:]
    slip = float(tail[:,13].mean())
    if (tail[:,13] < 0).any() or not np.all(tail[:,0] == 2):
        raise ValueError('Invalid slip or lost bilateral contact')
    return ('strong' if slip < LIMIT else 'base'), slip


def choose(history, stream, seed):
    packet = received(stream)
    if packet is None:
        raise ValueError('No unique pre-transfer packet')
    return decide(noisy(history, 100, packet, seed))


def design():
    return dict(poll_us=POLL, apply_us=END, stamp_us=-STEP, seq=SEQ,
                limit_mm_s=LIMIT, moves=MOVES, cases=SPECS, seeds=SEEDS,
                faults=FAULTS, mesh=9, step_us=100, lower_ms=180, target_mm=[21,-32],
                tolerance_mm=5, trigger='fallback only; strong below threshold else base')
