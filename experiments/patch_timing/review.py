"""Read-only replay of causal decisions and independent checks on archived C7 traces."""
from pathlib import Path
import sys
import hashlib
import itertools
import math
import argparse
import numpy as np
from protocol import read, dump, digest, matrix, inspect, write_csv, rows
from source_motion import reference, folder, config
from run_timing import determine, arrays, feedback
from packets import window, STEP
from verify_adaptive import verify_prefix
from experiment import rig, T


def locate(root,c):
    parent=folder(root,c)
    idx=read(parent/'index.json')
    if idx['case']!=c:
        raise ValueError('case definition mismatch')
    return idx,parent/idx['folder']


def extremes(q,h,r,command,wait):
    # Reconstruct requested grip TCP in the bench frame independently of the IK solution.
    start=len(q)-1-(48+18+4+6+44+60+36+17+36+300+36)
    assert start==300
    path=[[-24,0,0]]
    for goal,n in [([0,0,0],48),([0,0,0],28),([0,0,28],44),([4,-28,28],60),([4,-28,8],36),
                   ([4,-28,10],17),([-18,-28,10],36)]:
        t=np.arange(1,n+1)[:,None]/n
        path.extend(path[-1]+(np.array(goal)-path[-1])*t*t*(3-2*t))
    path=np.array(path,dtype=float)
    k=np.arange(len(path))
    u=np.clip((k-216)/8,0,1)
    w=u*u*(3-2*u)
    path[:,0]+=r['pickup_shift_mm']*(1-w)-w
    path[:,1]-=6.95*w
    t=np.clip((k-180-wait)/(36-wait),0,1)
    path[:,:2]+=(t**3*(10-15*t+6*t*t))[:,None]*command
    _,_,_,left,right=rig('C7')
    expected=(h@T)[:3,:3]@left.grip+(h@T)[:3,3]+path@h[:3,:3].T*.001
    tcp,_,e=left.pose(q[:,:11])
    error=np.linalg.norm(tcp[start:start+len(path)]-expected,axis=1)*1000
    if error.max()>1.0:
        raise ValueError('grip tracking discrepancy '+str(error.max()))
    lo=np.r_[left.lo,right.lo]
    hi=np.r_[left.hi,right.hi]
    m=np.minimum(q-lo,hi-q)
    vel=np.abs(np.diff(q,axis=0))/.005
    peak=np.maximum((vel[:,:6]/left.speed).max(1),(vel[:,11:]/right.speed).max(1))
    joint=np.unravel_index(np.argmin(m),m.shape)
    return dict(tcp_error_mm=error.max(),tcp_ms=int((start+np.argmax(error))*5),
                left_axis_tick_ms=int(np.argmax(np.linalg.norm(e,axis=1))*5),
                min_margin_deg=np.rad2deg(m.min()),limit_ms=int(joint[0]*5),joint=int(joint[1]),
                peak_speed_ms=int((np.argmax(peak)+1)*5),speed_ratio=peak.max())


def evaluate(root,c):
    idx,d=locate(root,c)
    r=read(d/'result.json')
    geo=read(d/'audit.json')
    rec,_=inspect(d)
    assert idx['qualified']==rec['qualified']
    us=c['us']
    a,q,ctrl,h=arr=arrays(d)
    assert (r['dt'],r['mesh'],r['mu'],r['pickup_shift_mm'])==(us/1e6,c['n'],c['mu'],c['shift'])
    assert (r['target_mm'],r['params'],r['transfer_bias_mm'],r['command_mm'],r['angle'])==([21,-32],[8,36,2,17],[4,4],[-1,-6.95],.418)
    protocol=read(root/'protocol.json')
    assert geo['ports_m']==protocol['ports_m']['C7']
    np.testing.assert_array_equal(q[0],protocol['root_rad'])
    assert geo['passed'] and geo['arm_gap_mm']>=2 and min(geo['ratios'])>=.01 and geo['fixture_gap_mm']>0
    assert len(q)==906 and len(a)*us==4525000 and r['steps']==len(a)
    s=r['phase_start']
    cut=s['lower']
    stream,e=determine(c)
    xy=(0.,0.)
    wall={}
    prefix=len(a)
    if c['mode']!='F':
        log=read(d.parent/'events.json')
        assert stream==log['packets']
        assert idx['protocol']==digest(root/'protocol.json')
        assert idx['physics']==digest(d/'physics.npz')
        if log['event']['fallback'].startswith('invalid_'):
            raise ValueError('Rejected trajectory requires manual review: '+c['id'])
        assert log['event']==e
        wall=log['wall']
        if e['apply'] is not None:
            history=window(a[:cut+e['decision']//us],cut,us,e)
            xy,meta=feedback(history,c,e)
            assert r['lower_sensor']==meta and [r['lower_x_mm'],r['lower_y_mm']]==list(xy)
            assert e['apply']<=20000 and e['arrival']<=e['decision']<=e['complete']<=e['apply']
            if any(xy):
                prefix=cut+e['apply']//us
        else:
            assert 'lower_sensor' not in r
        assert idx['correction']==list(xy) and idx['prefix']==prefix
        fixed=arrays(locate(root,reference(c))[1])
        verify_prefix(fixed,arr,prefix,STEP//us)
    if c['mode']=='F':
        assert idx['digest']==digest(d/'path.npz')
    assert np.isclose(np.linalg.norm(a[-1,3:5]-[21,-32]),rec['error_mm'],rtol=0,atol=1e-12)
    read_ahead=e['apply'] is not None and (e['arrival']>e['decision'] or
        stream[e['seq']]['source']>e['decision'])
    late=e['apply'] is not None and (e['apply']>20000 or bool(e['fallback']))
    prefix_change=False
    if c['mode']!='F':
        steps=prefix//(STEP//us)+1
        prefix_change=any(not np.array_equal(x[:n],y[:n]) for x,y,n in
                          zip(fixed,arr,(prefix,steps,steps,4)))
    if read_ahead or late or prefix_change:
        raise ValueError('Trace causality failure')
    final=a[-100000//us:]
    rest=a[-50000//us:]
    stable=bool(np.all(final[:,7]==1) and not final[:,0].any() and np.ptp(final[:,3:6],axis=0).max()<.2)
    assert rec['stable']==stable
    assert rec['qualified']==(r['passed'] and geo['passed'] and rec['error_mm']<=5)
    leave=np.flatnonzero(a[s['release']: ,0]>0)
    last=s['release']+int(leave[-1]) if len(leave) else s['release']-1
    assert np.all(a[last+1:,0]==0)
    move=extremes(q,h,r,xy,(e['apply'] or 0)//STEP)
    assert abs(move['speed_ratio']-geo['speed_fraction'])<1e-10
    fingerprint=hashlib.sha256(q.tobytes()+a.tobytes()).hexdigest()
    return dict(**c,passed=rec['qualified'],failure=rec['failure'],x_mm=a[-1,3],y_mm=a[-1,4],
        dx_mm=a[-1,3]-21,dy_mm=a[-1,4]+32,error_mm=rec['error_mm'],inside=rec['error_mm']<=5,
        contact=rec['contact'],geometry=geo['passed'],stable100=stable,rest50=bool(r['checks']['resting']),
        span50_mm=np.ptp(rest[:,3:6],axis=0).max(),off_plate50=int(np.sum(rest[:,7]==0)),
        span100_mm=np.ptp(final[:,3:6],axis=0).max(),held=bool(np.all(a[s['lift']:s['release'],0]==2)),
        last_touch_ms=(last+1-s['release'])*us/1000,slip_mm_s=a[last,13],
        detach_speed_mm_s=np.linalg.norm(a[last+1,3:6]-a[last,3:6])*1e6/us,
        overlap_mm=rec['max_overlap_mm'],strain=r['peak_strain'],gap_mm=rec['gap_mm'],
        fixture_mm=rec['fixture_mm'],rcm_mm=rec['max_rcm_mm'],ratio=rec['min_ratio'],
        rod_mm=geo['min_rod_mm'],hinge_mm=geo['max_hinge_mm'],samples=geo['samples'],steps=len(a),
        **move,future_read=read_ahead,prefix_change=prefix_change,late=late,prefix_steps=prefix,cx_mm=xy[0],cy_mm=xy[1],fallback=e['fallback'],
        age_us=e['age'],stamp_us=e['stamp'],arrival_us=e['arrival'],decision_us=e['decision'],
        complete_us=e['complete'],apply_us=e['apply'],feedback_ms=wall.get('feedback_ms'),
        plan_ms=wall.get('plan_ms'),elapsed_s=idx['seconds'],trajectory=fingerprint)


def summarize(root,results):
    data=list(results.values())
    pairs=[]
    for k in data:
        if k['mode']!='B':
            continue
        a=results[k['group']+('_F' if k['family']=='mesh' else '_A')]
        pairs.append(dict(group=k['group'],family=k['family'],left=a['id'],right=k['id'],
                     control_mm=a['error_mm'],aligned_mm=k['error_mm'],gain_mm=a['error_mm']-k['error_mm'],
                     control_pass=a['passed'],aligned_pass=k['passed'],same_trace=a['trajectory']==k['trajectory']))
    grids=[]
    for mode in ('F','B'):
        mesh=[v for v in data if v['family']=='mesh' and v['mode']==mode]
        for a,b in itertools.combinations(mesh,2):
            if a['n']==b['n'] and max(a['us'],b['us'])!=2*min(a['us'],b['us']):
                continue
            if a['n']!=b['n'] and a['us']!=b['us']:
                continue
            grids.append(dict(first=a['id'],second=b['id'],distance_mm=math.hypot(
                a['x_mm']-b['x_mm'],a['y_mm']-b['y_mm']),same_xy_command=(a['cx_mm'],a['cy_mm'])==(b['cx_mm'],b['cy_mm'])))
    def stats(sub):
        return dict(count=len(sub),passed=sum(int(r['passed']) for r in sub),inside=sum(int(r['inside']) for r in sub),
                    worst_mm=max(r['error_mm'] for r in sub),mean_mm=np.mean([r['error_mm'] for r in sub]),
                    fallback=sum(bool(r['fallback']) for r in sub),distinct=len(set(r['trajectory'] for r in sub)))
    by={}
    for row in data:
        k=(row['fault'] if row['family']=='fault' else row['family'])+'_'+row['mode']
        by.setdefault(k,[]).append(row)
    def timing(field):
        a=np.array([v[field] for v in data if v[field] is not None])
        return dict(n=len(a),median_ms=np.median(a),p95_ms=np.percentile(a,95),max_ms=a.max(),over5=int(sum(a>5)))
    extra=[v['id'] for v in matrix().values() if v['family']=='unseen' and v['mode']=='A']
    assert len(extra)==6
    first={}
    for r in data:
        r['duplicate_of']=first.get(r['trajectory'],'')
        first.setdefault(r['trajectory'],r['id'])
    write_csv(root/'runs.csv',data)
    write_csv(root/'pairs.csv',pairs)
    write_csv(root/'mesh.csv',grids)
    keys=['gap_mm','fixture_mm','ratio','min_margin_deg','rod_mm','rcm_mm','overlap_mm','tcp_error_mm','speed_ratio','hinge_mm','error_mm']
    audit=dict(records=len(data),physics_steps=sum(r['steps'] for r in data),poses=sum(r['samples'] for r in data),
               rejected=sorted(p.name for p in root.glob('failed_*.json')),
               matched_prefixes=len([r for r in data if r['mode']!='F']),
               future_reads=sum(int(r['future_read']) for r in data),
               prefix_changes=sum(int(r['prefix_change']) for r in data),
               late_corrections=sum(int(r['late']) for r in data),
               checks={k:sum(int(r[k]) for r in data) for k in ['geometry','contact','held','stable100','rest50','inside','passed']})
    audit['extrema']={}
    for k in keys:
        fn=min if k in keys[:5] else max
        worst=fn(data,key=lambda x:x[k])
        audit['extrema'][k]=[worst[k],worst['id']]
    dump(root/'audit.json',audit)
    summary=dict(groups={k:stats(v) for k,v in by.items()},all_records=stats(data),
                 source_only=6,planning=timing('plan_ms'),feedback=timing('feedback_ms'))
    dump(root/'summary.json',summary)
    print(summary)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('--partial', action='store_true')
    args=ap.parse_args()
    root=args.root.resolve()
    config(root)
    cases=matrix()
    for c in list(cases.values()):
        f=reference(c)
        cases[f['id']]=f
    assert len(cases)==61
    results={}
    for k,c in cases.items():
        if args.partial and not (folder(root,c)/'index.json').exists():
            continue
        results[k]=evaluate(root,c)
        print('verified',k,results[k]['failure'],flush=True)
    if not args.partial:
        summarize(root,results)
