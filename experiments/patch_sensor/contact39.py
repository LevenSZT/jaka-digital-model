"""Reproduce a recorded contact rejection in verify mode. No accepted state edits."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sensor38 import Sensor, Rejected, STEPS
from run38 import save
from review38 import read
import xyz33


def inspect_rejection(trial):
    rejection = trial['rejected']
    if 'jaw_non_target' not in rejection['reason']:
        raise ValueError('Expected non-target rejection')
    controller = Sensor(trial['profile'], trial['case']['seed'], 'verify', trial['filtering'])
    original = xyz33.clone
    active = None

    def capture(src):
        nonlocal active
        active = original(src)
        return active

    with patch.object(xyz33, 'clone', capture):
        while not controller.done:
            before = controller.ms
            pose = controller.lab.d.qpos.copy()
            active = None
            try:
                controller.advance()
            except Rejected as exc:
                if (active is None or str(exc) != rejection['reason']
                        or STEPS[controller.index] != rejection['stage']
                        or controller.lane != rejection['lane']
                        or before != rejection['ms'] or controller.ms != before):
                    raise ValueError('Rejection not reproduced') from exc
                np.testing.assert_array_equal(pose, controller.lab.d.qpos)
                contacts = []
                for pair in active.d.contact:
                    ids = list(pair.geom)
                    bodies = active.m.geom_bodyid[ids]
                    if pair.dist <= 0 and set(bodies) & active.jaws:
                        contacts.append(dict(bodies=[active.m.body(i).name for i in bodies],
                                             geoms=[active.m.geom(i).name for i in ids],
                                             penetration_mm=-1000*float(pair.dist)))
                if not contacts:
                    raise ValueError('No active jaw contacts')
                return dict(rejection=rejection, trial_ms=active.ms,
                            retained_ms=controller.ms, contacts=contacts)
    raise ValueError('Unexpected success')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('trial', type=Path)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    save(args.out, inspect_rejection(read(args.trial)))
