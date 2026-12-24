"""Stage 23: delayed sensing on the frozen left CAD jaw bench. Times in ms."""
from dataclasses import dataclass
from pathlib import Path
import argparse
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'patch_adaptive'))
from adaptive import CASES, action, execute, check, folder, run as run_vector

GUARDS = (6, 7, 9, 10)
POLICIES = ('stale', 'aligned')


@dataclass(frozen=True)
class Pair:
    case: int
    lag: int
    seed: int = 0

    @property
    def spec(self):
        return CASES[self.case]

    def profile(self, mode):
        return f'{mode}_lag{self.lag}_s{self.seed}'

    def name(self, mode):
        return folder(self.spec, self.profile(mode))

    def timing(self, mode):
        if mode not in POLICIES or not 0 <= self.lag <= 20:
            raise ValueError('Unknown mode or untested delay')
        # Stale: use the most recent packet at t=0. Aligned: wait until
        # the packet stamped t=0 can be applied on the next 5 ms tick.
        wait = 0 if mode == 'stale' else 5*((self.lag+4)//5)
        return wait, max(wait, self.lag)


PAIRS = ([Pair(1, lag) for lag in (5, 10, 15, 18, 20)]
         + [Pair(i, 10) for i in (3, 4, 5, 9, 10)]
         + [Pair(1, 10, seed) for seed in (2301, 2302, 2303)])


def decide(history, us, pair, mode):
    wait, age = pair.timing(mode)
    data = history.copy()
    if pair.seed:
        # Common noise by position in the two observation windows.
        # Illustrative simulation perturbations, not calibrated tolerances.
        rng = np.random.default_rng(pair.seed)
        data[:, 3:5] += rng.normal(0, .1, (len(data), 2))
        data[:, 13] = np.maximum(0., data[:, 13] + rng.normal(0, .15, len(data)))
    xy, sensor = action(data, us, 'vector')
    sensor.update(policy=mode, lag_ms=pair.lag, wait_ms=wait, age_ms=age,
                  observation_end_ms=wait-age, seed=pair.seed)
    return xy, sensor


def simulate(root, indices):
    cache = {}
    for index in indices:
        pair = PAIRS[index]
        n, us, mu, x = pair.spec
        paths = []
        for mode in POLICIES:
            wait, age = pair.timing(mode)
            def choose(history, mode=mode, pair=pair, us=us):
                return decide(history, us, pair, mode)
            paths.append(execute(root, 'C7', us, mu, x, n, .418, 180,
                                 pair.profile(mode), cache, z=8, transfer=(4, 4),
                                 lower_controller=choose, lower_wait_ms=wait,
                                 observation_age_ms=age))
        for path in paths:
            check(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('indices', nargs='+', type=int, choices=range(len(PAIRS)))
    args = parser.parse_args()
    simulate(args.root.resolve(), args.indices)
