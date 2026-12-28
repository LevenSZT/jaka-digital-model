"""Run one independent physics world. Preserve failures as outcomes."""
import argparse
import json
from pathlib import Path
from sensor38 import Sensor, PROFILES, Rejected, STEPS
from servo37 import condition


def save(path,data):
    with path.open('x',encoding='utf8') as f:
        json.dump(data,f,ensure_ascii=False,allow_nan=False)


def run(seed,profile,filtering='median',mode='fast'):
    out=dict(case=condition(seed),profile=profile,filtering=filtering,mode=mode,passed=False)
    try:
        c=Sensor(profile,seed,mode,filtering)
    except Rejected as exc:
        return dict(out,rejected=dict(stage='setup',reason=str(exc)))
    while not c.done:
        try:
            c.advance()
        except Rejected as exc:
            out['rejected']=dict(stage=STEPS[c.index],lane=c.lane,ms=c.ms,reason=str(exc))
            break
    out.update(start=c.start.tolist(),start_ms=c.start_ms,ports=c.ports.tolist(),
               approach=c.approach,inputs=c.inputs,events=c.events,result=c.result,
               peak_mm=c.lab.peak,initial=c.scene['initial'],width=c.width,blackout=c.blackout,
               passed=bool(c.done and c.result['passed']))
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--profile',choices=PROFILES,default='mixed')
    p.add_argument('--seed',type=int)
    p.add_argument('--filtering',choices=('latest','median'),default='median')
    p.add_argument('--mode',choices=('fast','verify','full'),default='fast')
    a=p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    t=run(a.seed,a.profile,a.filtering,a.mode)
    save(a.out,t)
    print(t['passed'],t.get('rejected'),t.get('peak_mm'))
