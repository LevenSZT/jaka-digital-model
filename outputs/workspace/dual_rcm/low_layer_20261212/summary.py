"""Cross-check the two timings, central starts, and all 24 paired targets."""
from diagnose import OUT, SPEC, HOLDOUT, read, write, source
from run_holdout import digest
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt


def main():
    before={(r["pair"],r["name"]):r for r in read(OUT/"frame_check.json")}
    diag=read(OUT/"low_diagnostic.json")
    results={}
    fig,axs=plt.subplots(2,1,figsize=(10,6),layout="constrained",sharex=True)
    for suffix,ax in zip(("4","7"),axs):
        pair="refined_left_right_"+suffix
        rows=[]
        prefix=read(OUT/pair/"prefix.json")
        for name,xyz in SPEC["targets_mm"].items():
            folder=OUT/pair/name
            plan=read(folder/"plan.json")
            revised=read(folder/"slower/plan.json")
            assert revised["results"][0]["stages"][0]["waypoint_seconds"]==.075
            revised["results"][0]["stages"][0]["waypoint_seconds"]=.06
            assert plan==revised
            assert plan["results"][0]["right_park_q_rad"]==SPEC["starts"][suffix]["start_q_rad"][1]
            assert plan["right_target_m"]==(np.array(xyz)/1000).tolist()
            original=read(source(pair)/"plan.json")["results"][0]
            for a,b in zip(plan["results"][0]["stages"],original["stages"],strict=True):
                for key in ("path_waypoints_rad","q_rad","opening_samples"):
                    assert a.get(key)==b.get(key)
            row=read(folder/"result.json")
            slow=read(folder/"slower/result.json")
            history=prefix+read(folder/"trace.json")
            assert len(history)==row["samples"] and not any(s["failures"] for s in history)
            assert all(s["gap_mm"]>=2 and s["angle_deg"]<=3 and s["tip_error_mm"]<=3 and
                       max(s["left_rcm_mm"],s["right_rcm_mm"])<=3 for s in history)
            assert all(s["residual_mm"]<=.75 for s in read(folder/"ik.json"))
            assert not slow["frames"]["jumps"]
            for result in (row,slow):
                assert result["passed"] and [t["object"] for t in result["trials"]]==["ring","arc_0deg"]
                for trial in result["trials"]:
                    assert trial["clock_ok"] and trial["jaw_fixture_steps"]==0 and trial["passed"]
                    h={s["last"]:s for s in trial["history"]}
                    assert h["lift"]["lift_mm"]>25 and h["settle"]["jaws"]==0
                    assert all(h[k]["jaws"]==2 for k in ("close","lift","transfer"))
                    assert h["settle"]["seated" if trial["object"]=="ring" else "placed"]
                    assert max(trial["marker_errors_mm"].values())<=3
            old=read(HOLDOUT/pair/name/"result.json")
            nominal,=[d for d in diag if d["port"]==suffix and d["target"]==name]
            assert nominal["first_failure"]==old["failure"]
            rows.append(dict(name=name,old_pass=old["passed"],old_lift_deg=nominal["lift"][-1]["angle_deg"],
                             old_frame_jumps=len(before[pair,name]["jumps"]),
                             old_peak_deg=before[pair,name]["maxima"]["left"]["joint_deg"],
                             new_peak_deg=slow["frames"]["maxima"]["left"]["joint_deg"],
                             right_peak_deg=slow["frames"]["maxima"]["right"]["joint_deg"],
                             new_marker_error_mm=max(max(t["marker_errors_mm"].values()) for t in slow["trials"]),
                             new_lift_deg=next(s["angle_deg"] for s in reversed(history) if s["stage"]=="lift"),
                             final_plan_sha256=digest(folder/"slower/plan.json"),
                             **{k:v for k,v in row.items() if k not in ("name","trials")}))
        stats=dict(old_pass=sum(r["old_pass"] for r in rows),new_pass=sum(r["passed"] for r in rows),
                   unique_pose_checks=sum(r["samples"]-len(prefix) for r in rows)+len(prefix),
                   original_frame_jumps=sorted(set(r["old_frame_jumps"] for r in rows)),
                   revised_frame_jumps=0, min_gap_mm=min(r["min_gap_mm"] for r in rows))
        for k in ("left_task","right_task","left_pose","right_pose"):
            stats[k]=min(r[k]["minimum"] for r in rows)
        for k in ("peak_angle_deg","old_peak_deg","new_peak_deg","right_peak_deg","peak_tip_error_mm",
                  "peak_left_rcm_mm","peak_right_rcm_mm","new_marker_error_mm"):
            stats[k]=max(r[k] for r in rows)
        results[pair]=dict(summary=stats,targets=rows)
        print(pair,stats,flush=True)
        x=np.arange(len(rows))
        ax.bar(x-.18,[r["old_lift_deg"] for r in rows],.36,color="#a8b5c5",label="Original IK (diagnostic)")
        ax.bar(x+.18,[r["new_lift_deg"] for r in rows],.36,color="#24776d",label="Rotation-regularized IK")
        ax.axhline(3,ls="--",color="#bd482d",lw=1.5,label="3° limit")
        ax.set(ylabel="Rotation (deg)",ylim=(0,7),title=f"Right port {suffix}    |    Lift endpoint, fixed nominal start")
        ax.set_xticks(x,[r["name"] for r in rows])
    axs[0].legend(loc="upper left",ncol=3,frameon=False,fontsize=9)
    axs[1].set_xlabel("World target   ·   odd IDs: Z = −356 mm   /   even IDs: Z = −350 mm")
    fig.savefig(OUT/"rotation.png",dpi=150)
    plt.close(fig)
    write(OUT/"summary.json",results)


if __name__=="__main__":
    main()
