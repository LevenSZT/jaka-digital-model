"""Measure command concurrency, distinct from grasping or transferring the same part."""
import argparse
from pathlib import Path
import numpy as np
from station_cases import ROOT, dump
from protocol import write_csv
from scripts.dual_lab import Lab, library

CARRY={'lift','transfer','lower_to_peg'}
TOL_RAD=1e-6


def phases(key):
    lab=Lab(key)
    if not lab.arc or lab.m.neq or lab.m.nu!=2:
        raise ValueError('Unknown arc model')
    actuators={lab.m.jnt_bodyid[j] for j in lab.m.actuator_trnid[:,0]}
    if actuators!=lab.jaws or lab.tool in actuators:
        raise ValueError('Instrument assignment changed')
    node=lab.node
    output=[]
    elapsed=0
    for lane,phase,items in lab.timeline:
        row=dict(key=key,lane=lane,phase=phase,begin_ms=elapsed,duration_ms=0,
                 left_ms=0,right_ms=0,both_ms=0,right_path_mm=0.,carry=phase in CARRY)
        for nxt,_,seconds in items:
            q,_,right=lab.poses[node]
            new,_,target=lab.poses[nxt]
            change=abs(np.subtract(q,new))
            if change.shape!=(17,) or not np.all(np.isfinite(change)):
                raise ValueError('Unknown joint mapping')
            step=round(seconds*1000)
            left=bool(change[:11].max()>TOL_RAD)
            moving=bool(change[11:].max()>TOL_RAD)
            row['duration_ms']+=step
            row['left_ms']+=step*left
            row['right_ms']+=step*moving
            row['both_ms']+=step*(left and moving)
            row['right_path_mm']+=float(1000*np.linalg.norm(np.subtract(right,target)[:3,3]))
            elapsed+=step
            node=nxt
        output.append(row)
    if elapsed!=lab.plan['ms'] or not np.array_equal(lab.poses[node][0],lab.plan['root']):
        raise ValueError('Route timing or return changed')
    return output


def summarize(out):
    rows=[]
    stats=[]
    for key,plan in sorted(library()['plans'].items()):
        if plan['task']!='arc':
            continue
        data=phases(key)
        rows.extend(data)
        stats.append(dict(key=key,**{field:sum(r[field] for r in data)
            for field in ('duration_ms','left_ms','right_ms','both_ms','right_path_mm')},
            carrying_ms=sum(r['duration_ms'] for r in data if r['carry']),
            both_carry_ms=sum(r['both_ms'] for r in data if r['carry']),
            right_carry_ms=sum(r['right_ms'] for r in data if r['carry'])))
    write_csv(out/'arm_phases.csv',rows)
    write_csv(out/'arm_routes.csv',stats)
    report=dict(routes=len(stats),any_concurrency=sum(r['both_ms']>0 for r in stats),
                concurrent_carry=sum(r['both_carry_ms']>0 for r in stats),
                tolerance_rad=TOL_RAD,right_grasp_actuators=0,hand_over_verified=False)
    dump(out/'arm_summary.json',report)
    print(report)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('out',type=Path)
    summarize(ap.parse_args().out)
