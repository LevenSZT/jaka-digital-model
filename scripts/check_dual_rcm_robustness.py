"""Check port perturbations and plot the two-arm RCM shortlist."""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.compare_dual_rcm import ARMS, PortStudy, evaluate

OUT = ROOT/"outputs/workspace/dual_rcm"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refine",action="store_true")
    parser.add_argument("--plot-only",action="store_true")
    args = parser.parse_args()
    report = json.loads((OUT/"study.json").read_text(encoding="utf-8"))
    study = PortStudy()
    candidates = json.loads((OUT/"right_candidates.json").read_text(encoding="utf-8"))
    if not report["selected"]:
        raise RuntimeError("No feasible pair to perturb")
    best = report["selected"]
    if args.refine:
        records = []
        top = report["ranking"][0]["score"][0]
        for pair in report["pairs"]:
            validation = pair.get("validation")
            if validation is None or validation["passed"] != top:
                continue
            targets = [np.array(row["targets_m"]) for row in validation["samples"]]
            result = evaluate(study,pair,targets,.002,1,retreat=True,waypoint_step=.006)
            records.append(dict(left=pair["left"],right=pair["right"],right_seed=pair["right_seed"],
                                ports_m=pair["ports_m"],start_q_rad=pair["start_q_rad"],**result))
            print("refined",pair["right"],pair["right_seed"],result["passed"],flush=True)
        for record in records:
            passed = [row for row in record["samples"] if row["failure"] is None]
            record["minimum_inter_arm_gap_m"] = min(
                (row["inter_arm_gap_m"] for row in passed),default=None)
            record["maximum_rcm_error_m"] = max((row["rcm_m"] for row in passed),default=None)
        (OUT/"refined_paths.json").write_text(json.dumps(dict(waypoint_step_m=.006,pairs=records),
            indent=2,allow_nan=False),encoding="utf-8")
        return
    targets = [np.array(row["targets_m"]) for row in best["validation"]["samples"]
               if row["failure"] is None]
    if args.plot_only:
        plot_comparison(study,report,candidates,targets)
        return
    perturbations = []
    for axis in (1,2):
        for shift_mm in (-5,-2,2,5):
            ports = np.array(best["ports_m"])
            shifted = ports[1]+np.eye(3)[axis]*shift_mm/1000
            ports[1] = study.surface(study.local(shifted))
            nominal_tip = study.geometry("right",np.array(best["start_q_rad"][1]))["tip"]
            solved = study.solve("right",best["start_q_rad"][1],nominal_tip,ports[1],96)
            if solved.success:
                pair = dict(ports_m=ports.tolist(), start_q_rad=[best["start_q_rad"][0],solved.q.tolist()])
                result = evaluate(study,pair,targets,.002,1,retreat=True)
            else:
                result = dict(start_failure="right:ik",passed=0,total=len(targets),samples=[])
            perturbations.append(dict(world_axis="xyz"[axis],requested_shift_mm=shift_mm,
                actual_shift_mm=float(1000*np.linalg.norm(ports[1]-best["ports_m"][1])),**result))
            print(axis,shift_mm,result["passed"],result.get("start_failure"),flush=True)
    (OUT/"right_port_perturbation.json").write_text(json.dumps(dict(
        scope="Best pair; vary only the right port, projected back onto the shell; test its nominally passing held-out layouts.",
        perturbations=perturbations),indent=2,allow_nan=False),encoding="utf-8")

    plot_comparison(study,report,candidates,targets)


def plot_comparison(study,report,candidates,targets):
    best = report["selected"]
    fig = plt.figure(figsize=(13.2,6.1))
    fig.subplots_adjust(left=.04,right=.97,bottom=.13,top=.90,wspace=.56)
    ax = fig.add_subplot(1,2,1,projection="3d")
    chart = fig.add_subplot(1,2,2)
    t,p = np.mgrid[0:2*np.pi:35j,0:np.pi:18j]
    unit = np.stack([np.cos(t)*np.sin(p),np.sin(t)*np.sin(p),np.cos(p)],axis=-1)
    shell = (unit*study.radii)@study.axes.T+study.center
    ax.plot_wireframe(*np.moveaxis(shell,-1,0),color="#cbd8d9",linewidth=.5)
    for record in candidates:
        pt = record["port_m"]
        ax.scatter(*pt,color="#277b67" if record["start_q_rad"] else "#9a9a9a",s=27)
        ax.text(*pt,str(record["id"]+1),fontsize=8)
    for name,port,color in zip(ARMS,best["ports_m"],("#b94b38","#284ab3")):
        ax.scatter(*port,color=color,s=105,marker="*",label=f"Leading {name} port")
    for sample in targets:
        ax.plot(*sample.T,color="#7454a2",alpha=.55)
    ax.set(xlabel="X (m)",ylabel="Y (m)",zlabel="Z (m)",title="Ports and passing dual-arm targets")
    ax.legend(fontsize=8,loc="upper left")
    ax.view_init(22,-37)
    shortlisted = report["ranking"]
    counts = [row["score"][0] for row in shortlisted]
    gaps = [row["score"][1]*1000 for row in shortlisted]
    labels = [f"Right port {row['right']+1} / pose {row['right_seed']+1}" for row in shortlisted]
    bars = chart.barh(labels,counts,color=["#277b67"]+["#b0c9c5"]*(len(labels)-1))
    refined = OUT/"refined_paths.json"
    if refined.is_file():
        results = json.loads(refined.read_text(encoding="utf-8"))["pairs"]
        by_pose = {(p["right"],p["right_seed"]):p["passed"] for p in results}
        for i,row in enumerate(shortlisted):
            count = by_pose.get((row["right"],row["right_seed"]))
            if count is not None:
                chart.plot(count,i,marker="D",color="#8c3e28",label="6 mm retest" if i==0 else None)
        chart.legend(loc="lower right")
    chart.invert_yaxis()
    for bar,count,gap in zip(bars,counts,gaps):
        chart.text(count+.1,bar.get_y()+bar.get_height()/2,f"{count}/9   •   min gap {gap:.1f} mm",va="center")
    chart.set(xlim=(0,9.6),xticks=range(10),xlabel="Passed held-out trajectories",
              title="Held-out paired trajectory validation")
    chart.spines[["top","right"]].set_visible(False)
    fig.savefig(OUT/"pair_comparison.png",dpi=155)


if __name__=="__main__":
    main()
