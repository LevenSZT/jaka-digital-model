"""Verify scheduled commands and old archives, quantify step and mesh sensitivity."""
import argparse
from pathlib import Path
import numpy as np
from fixed import GROUPS, STEPS, frozen, locate, arrays, read, inspect, digest, dump, matrix
from protocol import write_csv
from stability import events
from compare_motion import KEYS, ProjectedPlan
from holdout import SEEDS, POLICIES, case
from physical import archived, decision
from run_timing import feedback, verify_prefix
from packets import window
from experiments.patch_timing.review import extremes


def record(out,previous,group,us):
    key,n=GROUPS[group]
    if us==100 and matrix()[key]['n']==n:
        return locate(previous/'contact',key)[1],True
    idx,path=locate(out,f'{group}_{us}')
    _,source=locate(previous/'contact',key)
    if (idx['path_sha']!=digest(path/'path.npz') or idx['source_sha']!=digest(source/'path.npz')
            or idx['source']!=key or idx['n']!=n or idx['us']!=us):
        raise ValueError('Wrong input path')
    return path,False


def rest_metrics(a,us):
    if us not in STEPS or a.shape[0]<100000//us or not np.isfinite(a).all():
        raise ValueError('Incomplete observation')
    last=a[-50000//us:]
    span=np.ptp(last[:,3:6],axis=0)
    x,y,z=span
    off=int(np.count_nonzero(last[:,7]!=1))
    return dict(dx50_mm=x,dy50_mm=y,dz50_mm=z,off_plate_samples=off,
                rest50=bool(not off and span.max()<.2))


def evaluate(path):
    r=read(path/'result.json')
    rec,_=inspect(path)
    geo=read(path/'audit.json')
    us=rec['us']
    a,q,ctrl,h=arrays(path)
    if (not geo['passed'] or len(a)*us!=4525000 or len(q)!=906 or len(ctrl)!=906
            or r['angle']!=.418 or r['mu']<=0):
        raise ValueError('Incompatible case')
    st=rest_metrics(a,us)
    if st['rest50']!=r['checks']['resting']:
        raise ValueError('Rest status disagrees')
    release=r['release_index']
    ev=events(r,a[release-30000//us:])
    point=a[-1,3:5]
    if abs(np.linalg.norm(point-[21,-32])-rec['error_mm'])>1e-8:
        raise ValueError('End position disagrees')
    return dict(n=r['mesh'],us=us,x_mm=point[0],y_mm=point[1],error_mm=rec['error_mm'],
        passed=rec['qualified'],failure=rec['failure'],**st,stable100=ev['stable_at_end'],
        revoked=ev['revoked'],first_free_ms=ev['first_free_ms'],retouches=ev['retouches'],
        plate_ms=ev['plate_ms'],lift_mm=r['lift_mm'],lower_dual=r['phase']['lower']['dual'],
        slip_mm=r['phase']['lower']['tangent_travel_mm'],overlap_mm=r['peak_overlap_mm'],
        gap_mm=geo['arm_gap_mm'],fixture_mm=geo['fixture_gap_mm'],max_rcm_mm=geo['max_rcm_mm'],
        ratio=min(geo['ratios']),samples=geo['samples'],steps=r['steps'])


def gap(a,b):
    return float(np.hypot(a['x_mm']-b['x_mm'],a['y_mm']-b['y_mm']))


def fixed_records(out,previous,models):
    data={}
    common=None
    pairs=[]
    for group,(_,n) in GROUPS.items():
        _,_,xy,plan=frozen(previous,models,group)
        if group=='common9':
            common=plan
        if group=='common11':
            for i in (0,1,3,4):
                np.testing.assert_array_equal(plan[i],common[i])
        rows=[]
        for us in STEPS:
            path,reused=record(out,previous,group,us)
            r=read(path/'result.json')
            if (r['pickup_shift_mm']!=1.1 or [r['lower_x_mm'],r['lower_y_mm']]!=list(xy)
                    or r['mesh']!=n or round(r['dt']*1e6)!=us or r['mu']!=.8):
                raise ValueError('Retuned motion or changed material')
            _,q,controls,h=arrays(path)
            for a,b in zip((q,controls,h),(plan[0],plan[3],plan[4])):
                np.testing.assert_array_equal(a,b)
            rows.append(dict(group=group,archived=reused,x_cmd_mm=xy[0],y_cmd_mm=xy[1],**evaluate(path)))
        data[group]=rows
        u,v,w=rows
        pairs.append(dict(group=group,gap_100_50_mm=gap(u,v),gap_50_25_mm=gap(v,w),
            gap_100_25_mm=gap(u,w),smaller_change=gap(v,w)<gap(u,v),
            same_verdict=len(set(row['passed'] for row in rows))==1))
    write_csv(out/'steps.csv',pairs)
    write_csv(out/'fixed.csv',[r for group in data.values() for r in group])
    return data


def projected_records(out,previous,models,archive):
    rows=[]
    solvers={}
    for key in KEYS:
        idx,path=locate(out/'projection',key)
        old,coarse=locate(models.parent,key)
        c=matrix()[key]
        evt=decision(c,0)
        wait=evt['apply']//1000
        r=read(path/'result.json')
        a,q,controls,h=trial=arrays(path)
        reference=archived(archive,c)
        full=arrays(reference)
        us=c['us']
        cut=r['phase_start']['lower']
        history=window(a[:cut+evt['decision']//us],cut,us,evt)
        xy,meta=feedback(history,c,evt)
        if (idx['event']!=evt or idx['command_mm']!=list(xy) or r['lower_sensor']!=meta or
                idx['original_sha']!=digest(reference/'physics.npz') or old['command_mm']!=list(xy)):
            raise ValueError('Input mismatch')
        verify_prefix(full,trial,cut+evt['apply']//us,5000//us)
        if c['shift'] not in solvers:
            solvers[c['shift']]=ProjectedPlan(c['shift'])
        m=solvers[c['shift']]
        m.prepare(models,wait)
        plan=m.solve(xy,wait)
        for actual,expected in zip((q,controls,h),(plan[0],plan[3],plan[4])):
            np.testing.assert_array_equal(actual,expected)
        np.testing.assert_array_equal(q[m.stop+1:],arrays(coarse)[1][m.stop+1:])
        np.testing.assert_array_equal(q[:,11:],full[1][:,11:])
        extra=extremes(q,h,r,xy,wait//5)
        if extra['tcp_error_mm']>.001 or extra['speed_ratio']>1 or extra['min_margin_deg']<0:
            raise ValueError('Projected path error')
        metrics=evaluate(path)
        if metrics['passed']!=idx['passed']:
            raise ValueError('Result mismatch')
        rows.append(dict(case=key,wait_ms=wait,full_mm=idx['old_mm'],full_ok=idx['old_pass'],
                         local_mm=old['error_mm'],local_ok=old['passed'],**metrics,**extra))
    write_csv(out/'projected.csv',rows)
    return rows


def held_path(out,seed,name):
    parent=out/'holdout'/str(seed)/name
    index=read(parent/'index.json')
    path=parent/index['folder']
    if (index['id']!=name or index['seed']!=seed or
            digest(path/'physics.npz')!=index['physics_sha']):
        raise ValueError('Changed held-out recording')
    return index,path


def independent(out,models):
    rows=[]
    model=ProjectedPlan(1.1)
    model.prepare(models,15)
    for seed in SEEDS:
        c,e=case(seed)
        trials=[]
        for name in POLICIES:
            index,path=held_path(out,seed,name)
            r=read(path/'result.json')
            trial=arrays(path)
            cut=r['phase_start']['lower']
            xy,sensor=feedback(window(trial[0][:cut+100],cut,100,e),c,e)
            if (index['seed']!=seed or index['event']!=e or index['command']!=list(xy)
                    or r['lower_sensor']!=sensor or r['mesh']!=9 or r['dt']!=.0001):
                raise ValueError('Held-out signal changed')
            if name=='projected':
                np.testing.assert_array_equal(trial[1],model.solve(xy,15)[0])
            trials.append(trial)
            rows.append(dict(seed=seed,method=name,x_cmd_mm=xy[0],y_cmd_mm=xy[1],
                             sim_budget_us=e['compute_us'],apply_us=e['apply'],**evaluate(path)))
        verify_prefix(*trials,cut+150,50)
    write_csv(out/'holdout.csv',rows)
    return rows


def review(out,previous,models,archive):
    counts=[]
    for root in (previous,models.parent,archive):
        sha=read(root/'manifest.json')
        sha=sha.get('files',sha)
        for name,value in sha.items():
            if digest(root/name)!=value:
                raise ValueError('Historical change '+name)
        counts.append(len(sha))
    data=fixed_records(out,previous,models)
    motion=projected_records(out,previous,models,archive)
    independent_rows=independent(out,models)
    rest=out/'rest_extension'
    ext=read(rest/'diagnostic.json')
    if digest(rest/'physics.npz')!=ext['physics_sha']:
        raise ValueError('Changed rest extension')
    old=arrays(record(out,previous,'rest9',100)[0])
    verify_prefix(old,arrays(rest),len(old[0]),50)
    audit=read(rest/'audit.json')
    if not audit['passed']:
        raise ValueError('Failed extended motion')
    new=[v for rows in data.values() for v in rows if not v['archived']]+motion+independent_rows
    if len(new)!=21:
        raise ValueError('Missing records')
    summary=dict(verified_archives=counts,new_trials=len(new),diagnostic=1,
        physical_steps=sum(v['steps'] for v in new)+read(rest/'result.json')['steps'],
        geometry_samples=sum(v['samples'] for v in new)+audit['samples'],
        min_gap_mm=min([v['gap_mm'] for v in new]+[audit['arm_gap_mm']]),
        min_fixture_mm=min([v['fixture_mm'] for v in new]+[audit['fixture_gap_mm']]),
        max_rcm_mm=max([v['max_rcm_mm'] for v in new]+[audit['max_rcm_mm']]),
        min_ratio=min([v['ratio'] for v in new]+audit['ratios']),
        mesh_delta_mm={str(a['us']):gap(a,b) for a,b in zip(data['common9'],data['common11'])},
        noise_trials=len(independent_rows),paired=len(motion),full=sum(v['full_ok'] for v in motion),local=sum(v['local_ok'] for v in motion),
        projected=sum(v['passed'] for v in motion),
        regressions=[v['case'] for v in motion if v['full_ok'] and not v['passed']],
        gains=[v['case'] for v in motion if not v['full_ok'] and v['passed']])
    dump(out/'summary.json',summary)
    print(summary)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for name in ('out','previous','models','archive'):
        ap.add_argument(name,type=Path)
    a=ap.parse_args()
    review(a.out,a.previous,a.models,a.archive)
