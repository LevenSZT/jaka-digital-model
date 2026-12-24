"""Discrete-event model. Only arrived headers reach choose(); no simulated true clock in the controller."""
import numpy as np

STEP = 5000
END = 20000
BOUNDARY = 8


def packets(case, offset=0):
    rng = np.random.default_rng(case['seed'])
    stream = []
    for seq in range(13):
        src = (seq-BOUNDARY)*STEP
        delay = case['lag']
        kind = case['fault']
        if kind == 'jitter':
            delay += int(rng.integers(-3,4))
        if kind == 'reorder':
            delay = {8:18,9:5}.get(seq,delay)
        lost = kind == 'loss' and seq in (8,9,10)
        stream.append(dict(seq=seq, source=src, stamp=src+offset,
                           boundary=seq==BOUNDARY, arrival=None if lost else src+1000*delay))
    if kind == 'loss':
        assert [p['seq'] for p in stream if p['arrival'] is None]==[8,9,10]
    if kind == 'reorder':
        assert stream[9]['arrival'] < stream[8]['arrival']
    return stream


def choose(mode, received, now, offset=0):
    # Gate on received sequence and phase, never on future arrivals or ground truth.
    if mode not in ('A','B','D'):
        raise ValueError('policy')
    if mode!='B' and now!=0:
        raise ValueError('snapshot timing')
    valid = {}
    for p in received:
        stamp = p['stamp']-offset
        if (p['arrival']>now or stamp>p['arrival'] or stamp!=(p['seq']-BOUNDARY)*STEP
                or p['boundary']!=(p['seq']==BOUNDARY) or now-stamp>END):
            continue
        if mode=='B' and not p['boundary']:
            continue
        valid.setdefault(p['seq'],p)
    return valid[max(valid)] if valid else None


def schedule(stream, mode, compute=0, offset=0):
    if not isinstance(compute,int) or compute<0:
        raise ValueError('invalid compute time')
    # Deliver in time order. A freezes its buffer at zero. B waits for one marker.
    headers = sorted(({k:p[k] for k in ('seq','stamp','boundary','arrival')}
                      for p in stream if p['arrival'] is not None),key=lambda p:p['arrival'])
    result=dict(mode=mode,compute_us=compute,seq=None,stamp=None,arrival=None,decision=None,
                complete=None,apply=None,age=None,fallback='')
    if mode=='F':
        return result
    waiting=[]
    selected=None
    now=0
    for p in headers:
        if p['arrival']>0:
            break
        waiting.append(p)
    selected=choose(mode,waiting,now,offset)
    if not selected and mode=='B':
        for p in headers:
            if p['arrival']<=0:
                continue
            if p['arrival']>END:
                break
            now=p['arrival']
            waiting.append(p)
            selected=choose(mode,waiting,now,offset)
            if selected:
                break
    if selected is None:
        invalid=any(p['boundary'] for p in waiting) if mode=='B' else bool(waiting)
        result.update(decision=END if mode=='B' else 0,
                      fallback='invalid_stamp_or_age' if invalid else 'missing_by_deadline')
        return result
    complete=now+compute
    start=max(10000 if mode=='D' else 0, ((complete+STEP-1)//STEP)*STEP)
    result.update(seq=selected['seq'],stamp=selected['stamp'],arrival=selected['arrival'],
                  decision=now,complete=complete,age=now-(selected['stamp']-offset))
    if start>END:
        result['fallback']='compute_timeout'
    else:
        result['apply']=start
    return result


def window(data, cut, us, event):
    # Physical samples indexed by the start of integration interval [t,t+dt).
    end=cut+(event['seq']-BOUNDARY)*STEP//us
    start=end-40000//us
    if start<0 or end>len(data) or event['arrival']>event['decision']:
        raise ValueError('history unavailable')
    return data[start:end].copy()


def noisy(history, us, event, seed):
    if history.shape!=(40000//us,14) or not np.isfinite(history).all():
        raise ValueError('invalid observation')
    a=history.copy()
    if seed:
        # The first source sample in this stream starts at -80 ms.
        i=event['seq']*STEP//us
        rng=np.random.default_rng([seed,24])
        z=rng.standard_normal((i+len(a),3))[i:]
        a[:,3:5]+=z[:,:2]*.1
        a[:,13]=np.maximum(0,a[:,13]+z[:,2]*.15)
    return a
