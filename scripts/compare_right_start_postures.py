"""Matched virtual right-arm starts at one TCP position for two RCM candidates."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.check_joint_port_perturbation import FACTORIAL_LAYOUTS, OUT, SCENARIOS, evaluate_case, summarize
from scripts.compare_dual_rcm import PortStudy

ROLL_OFFSETS_RAD = (-.8,-.4,0.,.4,.8)
START_TCP_M = np.array([-.660,.056,-.353])
DESIGN = [SCENARIOS[i] for i in (0,3,4,6,8)]
REPORT = OUT/"matched_right_postures.json"


def plot_report(report):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    offsets=report["seed_offsets_rad"]
    total=len(report["layouts"])*len(report["scenarios"])
    fig,axes=plt.subplots(1,2,figsize=(10,4.3),sharey=True,layout="constrained")
    for ax,(port,stats) in zip(axes,report["ports"].items(),strict=True):
        direct=np.array(stats["direct_by_seed"])
        passed=np.array(stats["passed_by_seed"])
        x=np.arange(len(offsets))
        ax.bar(x,direct,color="#176c6a",label="Direct")
        ax.bar(x,passed-direct,bottom=direct,color="#e3a844",label="After retry")
        ax.bar(x,total-passed,bottom=passed,color="#c9ced1",label="Unresolved")
        for i,n in enumerate(passed):
            ax.text(i,total+.4,str(n),ha="center")
        ax.set(xticks=x,xticklabels=[f"{s:+.1f}" for s in offsets],xlabel="IK seed offset (rad)",
               title="Right port "+port.split("_")[-1],ylim=(0,total+3))
    axes[0].set_ylabel("Virtual paths per start")
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=3,loc="outside lower center",frameon=False)
    fig.savefig(REPORT.with_suffix(".png"),dpi=160)
    plt.close(fig)


def find_starts(source):
    study = PortStudy()
    names = [f"refined_left_right_{i}" for i in (4,7)]
    center = np.mean([source["candidate_starts_rad"][n][1] for n in names],axis=0)
    left_start = source["candidate_starts_rad"][names[0]][0]
    if left_start != source["candidate_starts_rad"][names[1]][0]:
        raise ValueError("A matched comparison needs the same left posture")
    records = {}
    for name in names:
        ports = np.array(source["candidates"][name])
        study.set_ports(ports)
        study.move_meshes("left",left_start)
        for i,offset in enumerate(ROLL_OFFSETS_RAD):
            seed = center.copy()
            seed[-1] += offset
            solved = study.solve("right",seed,START_TCP_M,ports[1],96)
            error,stats = study.kinematics("right",solved.q,ports[1],START_TCP_M)
            study.move_meshes("right",solved.q)
            failure = "right:ik" if not solved.success else error or study.collision(("left","right"))
            if not failure and study.managers["left"].min_distance_other(study.managers["right"]) < .002:
                failure = "arm_clearance"
            key = f"{name}_seed_{i+1}"
            records[key] = dict(port=name,seed_index=i+1,seed_rad=seed.tolist(),start_failure=failure,
                ports_m=ports.tolist(),start_q_rad=[left_start,solved.q.tolist()],right_start_metrics=stats,
                achieved_tip_m=study.geometry("right",solved.q)["tip"].tolist())
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--plot-only",action="store_true")
    args = parser.parse_args()
    if args.plot_only:
        plot_report(json.loads(REPORT.read_bytes()))
        return
    source=json.loads((OUT/"joint_port_perturbation_factorial_retry.json").read_bytes())
    starts=find_starts(source)
    jobs=[]
    rows=[]
    for name,record in starts.items():
        print(name,record["start_failure"] or "valid",flush=True)
        for scenario in DESIGN:
            if record["start_failure"]:
                rows.append(dict(candidate=name,scenario=scenario[0],start_failure=record["start_failure"],
                                 passed=0,total=len(FACTORIAL_LAYOUTS),samples=[]))
            else:
                jobs.append((name,record,scenario,FACTORIAL_LAYOUTS,True))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(evaluate_case,jobs):
            rows.append(row)
            print(row["candidate"],row["scenario"],row["passed"],flush=True)
    scores={key:summarize([r for r in rows if r["candidate"]==key]) for key in starts}
    ports={}
    for name in sorted({v["port"] for v in starts.values()}):
        keys=[k for k,v in starts.items() if v["port"]==name]
        passes=[scores[k]["passed"] for k in keys]
        valid=np.array([starts[k]["start_q_rad"][1] for k in keys if not starts[k]["start_failure"]])
        # Compare the actual IK solutions, since separate numerical seeds can converge together.
        distances=[float(np.linalg.norm(a-b)) for i,a in enumerate(valid) for b in valid[i+1:]]
        ports[name]=dict(valid_starts=len(valid),passed_by_seed=passes,median_passed=float(np.median(passes)),
            worst_passed=min(passes),best_passed=max(passes),direct_by_seed=[scores[k]["direct_passed"] for k in keys],
            min_start_separation_rad=min(distances,default=None),max_start_separation_rad=max(distances,default=None))
    report=dict(ports=ports,starts=starts,seed_scores=scores,rows=rows,target_tcp_m=START_TCP_M.tolist(),
                seed_offsets_rad=ROLL_OFFSETS_RAD,layouts=FACTORIAL_LAYOUTS,scenarios=DESIGN,ik_start_iters=96,
                waypoint_mm=6,joint_step_deg=1,arm_clearance_mm=2,retry=True)
    pending=REPORT.with_suffix(".tmp")
    pending.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    pending.replace(REPORT)
    plot_report(report)
    print(json.dumps(ports,indent=2))


if __name__=="__main__":
    main()
