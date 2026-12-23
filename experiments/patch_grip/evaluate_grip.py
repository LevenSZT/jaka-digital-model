"""Re-evaluate contact events from the physics clock and check all paired prefixes."""
from pathlib import Path
import csv
import sys
import json
import numpy as np
from grip import events,p
from policy import action,SEEDS
from report import read,measure


def write_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def loss_metrics(a,r,us):
    s=r['phase_start']
    lower=a[s['lower']:s['release']]
    if len(lower)*us!=r['lower_ms']*1000:
        raise ValueError('Wrong descent timing')
    loss=np.flatnonzero(lower[:,0]!=2)
    i=int(loss[0]) if loss.size else len(lower)
    j=s['lower']+i
    force=lambda k:float(a[k-10000//us:k,11:13].sum(axis=1).mean())
    first=np.flatnonzero(lower[:,7])
    return dict(lower_loss_ms=(i+1)*us/1000 if loss.size else '',
                loss_fraction=(i+1)/len(lower) if loss.size else '',
                support_before_loss=bool(lower[:i,8].any()) if loss.size else '',
                first_plate_ms=(int(first[0])+1)*us/1000 if first.size else '',
                loss_height_mm=lower[i,5] if loss.size else '',
                lift_start_N=force(s['lift']),lower_start_N=force(s['lower']),
                prior_loss_N=force(j) if loss.size else '',
                prior_loss_slip_mm_s=float(a[j-5000//us:j,13].mean()) if loss.size else '',
                held_at_open=bool(lower[-1,0]==2))


def inspect(folder):
    rec=measure(folder)
    r=read(folder/'result.json')
    us=rec['us']
    with np.load(folder/'physics.npz') as data:
        a,c=data['rows'],data['controls']
    if len(a)!=r['steps'] or len(c)!=len(a)//(5000//us)+1 or not np.isfinite(a).all():
        raise ValueError('Incomplete trace')
    if rec['geometry']=='':
        raise ValueError('Missing audit')
    f=read(folder/'frames.json')
    if len(f[0]['xyz'])!=r['mesh']**2 or not np.array_equal(
            a[5000//us-1::5000//us],np.array([frame['row'] for frame in f])):
        raise ValueError('Frame mismatch')
    cut=r['release_index']
    stats=events(r,a[cut-30000//us:])
    loss=loss_metrics(a,r,us)
    if loss['lower_loss_ms']!='' and abs(loss['lower_loss_ms']-r['phase']['lower']['first_loss_ms'])>1e-7:
        raise ValueError('First loss disagrees')
    s=r.get('sensor',{})
    hist=a[cut-40000//us:cut]
    if s:
        cmd,sensor=action(hist,us,rec['shift'],s['kind'],s['lag_ms'],s['seed'])
        if sensor!=s or list(cmd)!=r['command_mm']:
            raise ValueError('Cannot reconstruct feedback decision')
    tx,ty=r.get('transfer_bias_mm',[0,0])
    rec.update(transfer_x=tx,transfer_y=ty,z=r['params'][0],mesh=r['mesh'],angle=r['angle'],depth=r.get('grip_depth_mm',0.),
               duration_ms=r['lower_ms'],dx=r['command_mm'][0],dy=r['command_mm'][1],
               stable=stats['stable_at_end'],revoked=stats['revoked'],mode=s.get('mode','fixed'),
               lag_ms=s.get('lag_ms',''),seed=s.get('seed',''),weight=s.get('weight',''),**loss)
    return rec,hist.copy()


def compare(root,old,new):
    if any(old[k]!=new[k] for k in ('arm','us','mu','shift','mesh','angle','z','depth','transfer_x','transfer_y','duration_ms','lag_ms','seed')):
        raise ValueError('Unmatched inputs')
    cut=read(root/old['id']/'result.json')['release_index']
    ticks=cut//(5000//old['us'])
    for name,fields in [('physics.npz',{'rows':cut,'controls':ticks+1}),('path.npz',{'Q':ticks+1})]:
        with np.load(root/old['id']/name) as a,np.load(root/new['id']/name) as b:
            if any(not np.array_equal(a[k][:n],b[k][:n]) for k,n in fields.items()):
                raise ValueError('Changed pre-release state')
    return dict(control=old['id'],trial=new['id'],old_mm=old['error_mm'],blend_mm=new['error_mm'],
                improvement_mm=old['error_mm']-new['error_mm'],old_pass=old['qualified'],
                blend_pass=new['qualified'],matched_physics_steps=cut)


def sensitivity(hist,us,shift):
    for kind in ('old','blend'):
        base=action(hist,us,shift,kind,0,0)[0]
        for lag in range(21):
            for seed in (0,*SEEDS):
                cmd,s=action(hist,us,shift,kind,lag,seed)
                yield dict(kind=kind,lag_ms=lag,seed=seed,dx=cmd[0],dy=cmd[1],
                           mode=s['mode'],command_change_mm=np.linalg.norm(np.subtract(cmd,base)))


def evaluate(root):
    records={}
    stress=[]
    for path in sorted(root.glob('*/result.json')):
        r,hist=inspect(path.parent)
        records[r['id']]=r
        if r['profile'].startswith('old-') and r['lag_ms']==10:
            stress.extend(dict(source=r['id'],**item) for item in sensitivity(hist,r['us'],r['shift']))
    paired=[compare(root,r,records[k.replace('_old-','_blend-')]) for k,r in records.items() if '_old-' in k]
    baselines=[root/p.folder('C7',100,.85,1.1,f'n{n}_0.410_180_fixed') for n in (7,9,11)]
    for filename,field in [('path.npz','Q'),('physics.npz','controls')]:
        with np.load(baselines[0]/filename) as base:
            for other in baselines[1:]:
                with np.load(other/filename) as trial:
                    if not np.array_equal(base[field],trial[field]):
                        raise ValueError(f'Mesh comparison changed {field}')
    rows=list(records.values())
    write_csv(root/'runs.csv',rows)
    write_csv(root/'pairs.csv',paired)
    write_csv(root/'commands.csv',stress)
    counts=dict(total=len(rows),physics=sum(r['contact'] for r in rows),
                geometry=sum(r['geometry'] for r in rows),passed=sum(r['qualified'] for r in rows),
                pairs=len(paired),commands=len(stress))
    for kind in ('old','blend'):
        change=[r['command_change_mm'] for r in stress if r['kind']==kind]
        counts[kind]=dict(max_mm=max(change),p95_mm=np.percentile(change,95),mean_mm=np.mean(change))
    (root/'summary.json').write_text(json.dumps(counts,indent=2,allow_nan=False))
    print(counts)
    return rows,paired


if __name__=='__main__':
    evaluate(Path(sys.argv[1]))
