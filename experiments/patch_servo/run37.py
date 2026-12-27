"""Replay matched C7 trials from independently initialized physics worlds."""
import argparse
import json
from pathlib import Path
from servo37 import Servo, STEPS, Rejected, POLICIES, condition


def run(policy,seed,mode='fast'):
    out=dict(policy=policy,case=condition(seed),mode=mode)
    try:
        c=Servo(policy,seed,mode)
    except Rejected as e:
        return dict(out,rejected=dict(step='setup',reason=str(e)),passed=False)
    while not c.done:
        try:
            c.advance()
        except Rejected as e:
            out['rejected']=dict(step=STEPS[c.index],reason=str(e),state=c.observe())
            break
        print(policy,seed,c.events[-1]['stage'],c.ms,c.events[-1]['output'],
              [round(y,2) for y in c.yaw()],flush=True)
    out.update(start=c.start.tolist(),start_ms=c.start_ms,inputs=c.inputs,result=c.result,
               passed=bool(c.done and c.result['passed']),ports=c.ports.tolist(),
               approach=c.approach,events=c.events)
    print(policy,seed,out['passed'],out.get('rejected'),flush=True)
    return out


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('folder',type=Path)
    ap.add_argument('--seed',type=int)
    ap.add_argument('--policy',choices=POLICIES)
    ap.add_argument('--mode',choices=('fast','verify','full'),default='fast')
    args=ap.parse_args()
    args.folder.mkdir(parents=True,exist_ok=True)
    for policy in ([args.policy] if args.policy else POLICIES):
        p=args.folder/f'{policy}_{args.seed if args.seed is not None else "nominal"}.json'
        if p.exists():
            raise FileExistsError(p)
        trial=run(policy,args.seed,args.mode)
        with p.open('x',encoding='utf8') as f:
            json.dump(trial,f,allow_nan=False,ensure_ascii=False)
