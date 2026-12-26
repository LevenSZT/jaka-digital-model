"""Clocked C7 physical trials. Only an arrived observation can modify future ticks."""
import argparse
from pathlib import Path
from time import perf_counter_ns
import numpy as np
from station_cases import PRESETS, validate, read, dump, digest, folder
from fixed import simulate, check, inspect, arrays, RefinedPlan
from projected import ProjectedPlan, LocalPlan
from run_timing import feedback, verify_prefix
from packets import schedule, packets, STEP, END, window
from stability import RestMonitor


def dispatch(c):
    stream=packets(c)
    event=schedule(stream,'B',0)
    # The next boundary after polling is reserved for applying the result.
    tick=event['apply']
    event.update(poll=tick,apply=None,complete=None,compute_us=None)
    if tick is not None and tick+STEP>END:
        event['fallback']='no_slot'
    return stream,event


def outcome(poll,elapsed_us):
    if poll is None or poll%STEP or poll<0 or elapsed_us<0:
        raise ValueError('Bad time')
    if poll+STEP>END:
        return None,'no_slot'
    if elapsed_us>STEP:
        return None,'over_budget'
    return poll+STEP,''


def planner(m,policy,xy,wait):
    if policy=='P':
        return m.solve(xy,wait)
    if policy=='L':
        return LocalPlan.solve(m,xy,wait)
    if policy=='D':
        return m.solve(xy,wait,'lower')
    raise ValueError('Unknown policy')


class Monitor:
    def __init__(self):
        self.rest=RestMonitor(100)
        self.trace=[]
        self.elapsed=0
        self.first=None
    def update(self,tick,phase,block):
        if phase=='release' and self.first is None:
            self.first=tick
        if self.first is None:
            return
        if tick!=self.first+len(self.trace):
            raise ValueError('Missing tick')
        self.elapsed+=5
        state=self.rest.push(block,self.elapsed)
        self.trace.append(dict(tick=tick,ms=self.elapsed,ready=state,
                          revoked=self.rest.revocations,since=self.rest.since))


def check_standby(m, standby):
    command, plan = standby
    if (np.shape(command) != (2,) or not np.isfinite(command).all()
            or not any(command) or plan[2] != m.base[2]):
        raise ValueError('Invalid standby motion')
    prefix_ticks = m.cut + END//STEP + 1
    for i in (0, 1):
        if plan[i].shape != m.base[i].shape or not np.isfinite(plan[i]).all():
            raise ValueError('Malformed trajectory')
        np.testing.assert_array_equal(plan[i][:prefix_ticks], m.base[i][:prefix_ticks])
    for i in (3, 4):
        np.testing.assert_array_equal(plan[i], m.base[i])
    np.testing.assert_array_equal(plan[0][:,11:], m.base[0][:,11:])
    return command, plan


def run(dest,root,c,cache,progress=None,*,standby=None,recovery=None):
    ref=validate(root,c)
    base=arrays(ref)
    cut=read(ref/'result.json')['phase_start']['lower']
    stream,event=dispatch(c)
    m=(RefinedPlan if c['policy']=='D' else ProjectedPlan)(c['shift'])
    np.testing.assert_array_equal(m.base[0],base[1])
    monitor=Monitor()
    wall={}
    used=m.base
    command=(0.,0.)
    options={}
    # Optional offline experiment. The backup trajectory is queued before
    # integration; its first departure from the base is AFTER the deadline.
    # A timely zero correction must also cancel this backup.
    if standby is not None:
        command,used=check_standby(m,standby)
        options.update(lower_controller=lambda history:(command,{}),
                       lower_solver=lambda xy,ms:used,lower_wait_ms=END//1000)
    if recovery is not None:
        if standby is not None or cache or c['lag'] < 10:
            raise ValueError('Recovery requires a fresh trial and lag >=10 ms')
        recovery.prepare(m)
        primary_history=[]
        primary_meta=None

    def tick(i,phase,block):
        nonlocal primary_meta
        if recovery is not None and primary_needed:
            if m.cut-8 < i <= m.cut:
                primary_history.append(block.copy())
            if i == m.cut+poll//STEP:
                _,primary_meta=observe(np.concatenate(primary_history))
        monitor.update(i,phase,block)
        if progress:
            progress(i,monitor,event,wall)

    primary_needed=not event['fallback']
    if primary_needed:
        poll=event['poll']
        wait=(poll+STEP)//1000
        m.prepare(root/'models',wait)
        # Warm the array and linear algebra paths without looking at this trial's samples.
        planner(m,c['policy'],(-1.,-1.),wait)

        def observe(history):
            nonlocal used,command
            start=perf_counter_ns()
            info={}
            try:
                cmd,info=feedback(history,c,event)
                mid=perf_counter_ns()
                candidate=planner(m,c['policy'],cmd,wait)
            except (ValueError,np.linalg.LinAlgError,FloatingPointError) as exc:
                event.update(fallback='invalid_plan',detail=str(exc))
                return command,info
            end=perf_counter_ns()
            elapsed=(end-start+999)//1000
            extra=6000 if c['fault']=='timeout' else 0
            wall.update(feedback_ms=(mid-start)/1e6,plan_ms=(end-mid)/1e6,
                        elapsed_ms=(end-start)/1e6,injected_us=extra)
            apply,reason=outcome(poll,elapsed+extra)
            event.update(apply=apply,fallback=reason,compute_us=elapsed+extra,
                         complete=poll+elapsed+extra,proposed=cmd)
            if apply is not None:
                command,used=cmd,candidate
            return command,info

        def solve(xy,ms):
            if xy!=command or ms!=poll//1000:
                raise ValueError('Unexpected callback')
            return used

        options.update(lower_controller=observe,lower_solver=solve,lower_wait_ms=poll//1000,
                       observation_age_ms=(poll-event['stamp'])//1000)
    if recovery is not None:
        # The 10 ms primary poll above can affect tick +15 ms at the earliest.
        # At +15 ms use a separate, older packet only if the primary missed.
        if primary_needed and event['poll']!=10000:
            raise ValueError('Unsupported primary tick')
        def select(history):
            nonlocal command,used
            if primary_needed and primary_meta is None:
                raise ValueError('Missing primary decision')
            if event['apply'] is None:
                command,used,event['recovery']=recovery.pick(history,stream,c['seed'])
            return command,primary_meta or {}
        options.update(lower_controller=select,lower_solver=lambda xy,ms:used,
                       lower_wait_ms=15,observation_age_ms=20)
    parent=folder(dest,c)
    parent.mkdir(parents=True,exist_ok=False)
    path=simulate(parent,c,cache,on_tick=tick,**options)
    geo=check(path)
    if not geo['passed']:
        raise ValueError('Rejected geometry')
    a,q,ctrl,h=trial=arrays(path)
    activation=event['apply']
    if (standby is not None or recovery is not None) and activation is None:
        activation=END
        event.update(standby_us=activation)
    prefix=cut+activation//100 if activation is not None else len(a)
    verify_prefix(base,trial,prefix,50)
    for actual,expected in zip((q,ctrl,h),(used[0],used[3],used[4])):
        np.testing.assert_array_equal(actual,expected)
    r=read(path/'result.json')
    if 'proposed' in event:
        samples=window(a[:cut+event['poll']//100],cut,100,event)
        xy,meta=feedback(samples,c,event)
        if xy!=event['proposed'] or meta!=r['lower_sensor']:
            raise ValueError('Observation mismatch')
    rec,_=inspect(path)
    if rec['stable']!=monitor.rest.ready or rec['revoked']!=monitor.rest.revocations:
        raise ValueError('Rest history mismatch')
    dump(parent/'events.json',dict(event=event,wall=wall,packets=stream,rest=monitor.trace))
    idx=dict(folder=path.name,case=c,correction=command,prefix=prefix,qualified=rec['qualified'],
             error_mm=rec['error_mm'],failure=rec['failure'],stable=rec['stable'],revoked=rec['revoked'],
             protocol=digest(root/'protocol.json'),physics=digest(path/'physics.npz'),
             hashes={file.name:digest(file) for file in [parent/'events.json',*path.glob('*.json'),path/'path.npz']})
    dump(parent/'index.json',idx)
    print('DONE',c['id'],event['apply'],event['fallback'],wall.get('elapsed_ms'),rec['error_mm'],rec['failure'],flush=True)
    return path


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('keys',nargs='+',choices=list(PRESETS))
    a=ap.parse_args()
    cache={}
    for key in a.keys:
        run(a.root.resolve(),a.root.resolve(),PRESETS[key],cache)
