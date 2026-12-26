"""Dedicated loopback-only stage 28 lab. Uses the existing CAD renderer and job lifecycle."""
import argparse
from functools import lru_cache
import re
import time
from pathlib import Path
from station_cases import HERE, PRESETS, validate, read, dump, digest, folder
from live import run
import lab24


def check_input(root):
    validate(root,PRESETS['center_P'])


def write_progress(path,value):
    # A browser poll may briefly hold the previous JSON file open on Windows.
    # Retry atomic replacement outside the feedback timer. Never block integration
    # permanently for a nonessential status update.
    for delay in (.005,.01,.02,.04,.08):
        try:
            dump(path,value)
            return True
        except PermissionError:
            time.sleep(delay)
    return False


def worker(root,jid,key,*,standby=None,recovery=None):
    job=root/'browser'/jid
    if read(job/'request.json')!=dict(id=jid,key=key):
        raise ValueError('Request mismatch')

    def progress(i,monitor,event,wall):
        def report(paused):
            write_progress(job/'progress.json',dict(tick=i,paused=paused,
                 stable=None if not monitor or not monitor.trace else monitor.rest.ready,
                 revocations=monitor.rest.revocations if monitor else 0,
                 fallback=event.get('fallback'),elapsed_ms=wall.get('elapsed_ms')))
        while (job/'pause').exists():
            report(True)
            if (job/'step').exists():
                (job/'step').unlink()
                return
            time.sleep(.12)
        if i%5==0 or i==905:
            report(False)

    progress(0,None,{},dict())
    path=run(job,root,PRESETS[key],{},progress,standby=standby,recovery=recovery)
    dump(job/'done.json',dict(id=jid,key=key,tick=905,path=path.name))


def locate(root,key,jid='archive'):
    c=PRESETS[key]
    parent=root
    if jid!='archive':
        if not re.fullmatch('[0-9a-f]{16}',jid):
            raise ValueError('Invalid job id')
        parent=root/'browser'/jid
        if read(parent/'done.json')['key']!=key:
            raise ValueError('Wrong job')
    parent=folder(parent,c)
    idx=read(parent/'index.json')
    if idx['case']!=c or idx['protocol']!=digest(root/'protocol.json'):
        raise ValueError('Changed protocol')
    path=parent/idx['folder']
    if path.resolve().parent!=parent.resolve() or digest(path/'physics.npz')!=idx['physics']:
        raise ValueError('Changed run')
    for name in ('events.json','frames.json','result.json','audit.json','path.npz'):
        f=parent/name if name=='events.json' else path/name
        if digest(f)!=idx['hashes'][name]:
            raise ValueError('Changed '+name)
    return idx,path,read(parent/'events.json')


@lru_cache(maxsize=5)
def recording(root,key,jid):
    idx,path,events=locate(root,key,jid)
    rec=lab24.bundle(path,diagnostic=True)
    rec.update(index=idx,events=events,job=jid,
        faces=lab24.build(rail=5.5,n=idx['case']['n']).flex_elem.reshape(-1,3).tolist())
    return lab24.compress(rec)


class Station(lab24.Handler):
    presets=PRESETS
    script=HERE/'station.py'
    html=HERE/'station.html'
    js=HERE/'station.js'
    load_record=staticmethod(recording)

    def cases(self,root):
        return [dict(c,archived=(folder(root,c)/'index.json').exists()) for c in PRESETS.values()]


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('--port',type=int,default=0)
    ap.add_argument('--job',nargs=2)
    args=ap.parse_args()
    root=args.root.resolve()
    if args.job:
        jid,key=args.job
        if not re.fullmatch('[0-9a-f]{16}',jid) or key not in PRESETS:
            raise ValueError('Bad request')
        worker(root,jid,key)
    else:
        lab24.serve(root,args.port,Station,check_input)
