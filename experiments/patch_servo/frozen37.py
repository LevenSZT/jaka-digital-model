"""Ablation: apply nominal corrections to new physics, without updated feedback."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
from pathlib import Path

from batch37 import save
from servo37 import Servo, STEPS, Rejected, correction, condition


def freeze(nominal):
    if (nominal['case']!=condition(None) or nominal['policy']!='servo'
            or not nominal['passed']):
        raise ValueError('Need a successful nominal feedback run')
    schedule={}
    for e in nominal['events']:
        s=e['observation']
        key=(s['lane'],e['stage'])
        if key in schedule or e['output']!=correction(e['stage'],s,s['ms']):
            raise ValueError('Inconsistent nominal schedule')
        schedule[key]=e['output']
    if len(schedule)!=len(STEPS)*2-1:
        raise ValueError('Incomplete schedule')
    return schedule


class Frozen(Servo):
    def decision(self,stage,s):
        return self.schedule[self.lane,stage]


def run(folder,case,schedule):
    seed=case['seed']
    if condition(seed)!=case:
        raise ValueError('Condition mismatch')
    out=dict(case=case,mode='fast',policy='frozen',passed=False)
    try:
        c=Frozen('servo',seed)
    except Rejected as e:
        out['rejected']=dict(step='setup',reason=str(e))
    else:
        c.schedule=schedule
        while not c.done:
            try:
                c.advance()
            except Rejected as e:
                out['rejected']=dict(step=STEPS[c.index],reason=str(e),state=c.observe())
                break
        out.update(start=c.start.tolist(),start_ms=c.start_ms,inputs=c.inputs,
                   events=c.events,ports=c.ports.tolist(),approach=c.approach,
                   passed=bool(c.done and c.result['passed']),result=c.result)
    save(folder/f'frozen_{seed}.json',out)
    return seed,out['passed']


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('folder',type=Path)
    ap.add_argument('nominal',type=Path)
    ap.add_argument('protocol',type=Path)
    ap.add_argument('--workers',type=int,default=8)
    args=ap.parse_args()
    schedule=freeze(json.loads(args.nominal.read_text(encoding='utf8')))
    cases=json.loads(args.protocol.read_text(encoding='utf8'))['cases']
    args.folder.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[pool.submit(run,args.folder,case,schedule) for case in cases]
        for job in jobs:
            print(job.result(),flush=True)
