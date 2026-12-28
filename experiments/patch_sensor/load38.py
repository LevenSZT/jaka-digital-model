"""Isolated lateral impulse tests during lift, not full placements or calibrated loads."""
import argparse
from copy import copy
from pathlib import Path
import numpy as np

from sensor38 import Sensor, StreamLab, Rejected
from servo37 import world
from run38 import save

START_MS=800
DURATION_MS=80


def pulse(elapsed):
    """Weight multiplier envelope for the next 1 ms integration interval."""
    u=(elapsed-START_MS+.5)/DURATION_MS
    return float(np.sin(np.pi*u)) if 0<u<1 else 0.


class LoadLab(StreamLab):
    factor=0.
    closed_at=None
    applied_peak=0.

    def _contact(self,lane,name):
        try:
            super()._contact(lane,name)
        except Rejected as e:
            raise Rejected(f'{self.ms} ms · {e}') from e
        if name=='close':
            self.closed_at=self.ms
        if lane==1 and name=='transfer' and self.closed_at is not None:
            rid=self.rings[lane]
            mg=self.m.body_mass[rid]*np.linalg.norm(self.m.opt.gravity)
            load=self.factor*mg*pulse(self.ms-self.closed_at)
            self.d.xfrc_applied[rid,0]=load
            self.applied_peak=max(self.applied_peak,float(load))


class LoadTrial(Sensor):
    def make_lab(self):
        return world(LoadLab('C7-arc07'),self.case)


def probe(seed=2):
    c=LoadTrial('mixed',seed)
    c.advance()
    c.advance()
    assert c.closed and c.lab.contacts[1]==2
    before=c.lab.d.qpos.copy()
    mg=float(c.lab.m.body_mass[c.lab.rings[1]]*np.linalg.norm(c.lab.m.opt.gravity))
    out=dict(case=c.case,weight_N=mg,closed_ms=c.ms,start_ms=START_MS,
             duration_ms=DURATION_MS,axis='+X',probes=[])
    for factor in (0,1,3,10,30,100):
        t=copy(c)
        t.lab=copy(c.lab)
        t.lab.factor=factor
        item=dict(factor=factor,nominal_peak_N=mg*factor)
        try:
            t.advance()
        except Rejected as e:
            np.testing.assert_array_equal(t.lab.d.qpos,before)
            assert t.ms==c.ms and t.revision==c.revision and t.closed
            item.update(accepted=False,reason=str(e),retained_ms=t.ms)
        else:
            assert not np.any(t.lab.d.xfrc_applied)
            item.update(accepted=True,ms=t.ms,slip_mm=t.lab.peak,peak_N=t.lab.applied_peak,
                        hold=t.lab.retained()[1],height=t.lab.lift[1])
        np.testing.assert_array_equal(c.lab.d.qpos,before)
        out['probes'].append(item)
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--seed',type=int,default=2)
    a=p.parse_args()
    data=probe(a.seed)
    save(a.out,data)
    for trial in data['probes']:
        print(trial)
