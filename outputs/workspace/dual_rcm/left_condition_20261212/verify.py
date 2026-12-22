"""Check saved plans, contact stages, matched-grid results and near-threshold durations."""
from probe import BASE, HERE, read, write, np
from holdout import PAIRS, GRID, TARGETS, SPEC, digest
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap


def time_profile(root,pair,duration):
    rows=[r for r in read(root/pair/"prefix.json") if r["stage"]=="approach"]
    times=np.array([r["fraction"]*duration for r in rows])
    ratios=np.array([r["left_task"] for r in rows])
    assert np.all(np.diff(times)>0)
    assert ratios[0]<.01 and np.count_nonzero(np.diff(ratios<.01))==1
    stop=np.flatnonzero(ratios>=.01)[0]
    crossing=np.interp(.01,ratios[stop-1:stop+1],times[stop-1:stop+1])
    return times,ratios,dict(minimum=ratios.min(),initial=ratios[0],warning_s=crossing,
                             threshold_bracket_s=times[stop-1:stop+1].tolist())


def check_replays(record):
    assert record["passed"] and len(record["trials"])==2
    for trial in record["trials"]:
        assert trial["clock_ok"] and trial["jaw_fixture_steps"]==0
        assert set(trial["marker_errors_mm"])=={"lift","transfer"} and max(trial["marker_errors_mm"].values())<=3
        history={h["last"]:h for h in trial["history"]}
        assert all(history[s]["jaws"]==2 for s in ("close","lift","transfer"))
        assert history["lift"]["lift_mm"]>25 and history["settle"]["jaws"]==0
        assert history["settle"]["seated" if trial["object"]=="ring" else "placed"]


def verify_base(pair):
    rows=[]
    for name in SPEC["targets_mm"]:
        folder=HERE/pair/name
        revised=read(folder/"plan.json")["results"][0]
        old=read(BASE/pair/name/"slower/plan.json")["results"][0]
        for key in ("rcm_m","right_rcm_m","start_q_rad","right_park_q_rad"):
            assert old[key]==revised[key]
        assert old["stages"][1:]==revised["stages"][1:]
        assert revised["stages"][0]["path_waypoints_rad"][-1]==old["stages"][0]["path_waypoints_rad"][-1]
        row=read(folder/"result.json")
        assert digest(folder/"plan.json")==row["hash"] and not row["frames"]["jumps"]
        check_replays(row)
        rows.append(row)
    return dict(passed=len(rows),min_gap_mm=min(r["min_gap_mm"] for r in rows),
                max_rcm_mm=max(r["max_rcm_mm"] for r in rows),
                max_left_step_deg=max(r["frames"]["maxima"]["left"]["joint_deg"] for r in rows),
                max_arm_speed_fraction=max(r["peak_speed_fraction"] for r in rows),
                min_task_after_via=min(r["min_after_via"] for r in rows))


def main():
    fig,(top,bottom)=plt.subplots(2,1,figsize=(10,6.7),height_ratios=[2.4,1],layout="constrained")
    result={}
    for label,root,duration,color in (("Previous",BASE,5.85,"#8a6788"),("Replanned",HERE,6.18,"#007867")):
        x,y,stats=time_profile(root,PAIRS[1],duration)
        result[label]=stats
        top.plot(x,y,label=f"{label}   ·   {stats['warning_s']:.2f} s below 0.01",color=color,lw=2.2)
    top.axhline(.01,ls="--",color="#b04a30",lw=1.3)
    top.axvline(1.5,ls=":",color="#007867")
    top.text(1.55,.0175,"Via pose at 1.50 s",color="#007867",va="top")
    top.set(title="Left arm: conditioning during approach",xlabel="Time from original task posture (s)",
            ylabel="Task Jacobian min / max singular value",xlim=(0,6.25))
    top.legend(loc="lower right",frameon=False)
    result["previous_targets"]={pair:verify_base(pair) for pair in PAIRS}
    grid=read(GRID/"results.json")
    assert len({(r["name"],r["pair"]) for r in grid})==len(grid)==24
    cells=[]
    for pair in PAIRS:
        line=[]
        for name,xyz in TARGETS.items():
            row,=[r for r in grid if r["pair"]==pair and r["name"]==name]
            assert row["xyz_mm"]==xyz
            folder=GRID/pair/name
            if row["passed"]:
                plan=read(folder/"plan.json")
                assert plan["right_target_m"]==(np.array(xyz)/1000).tolist()
                assert not read(folder/"frames.json")["jumps"] and row["peak_angle_deg"]<=3
                check_replays(read(folder/"result.json"))
                line.append(1)
            else:
                assert row["failure"]=="flange_rotation" and row["peak_angle_deg"]>3 and row["physics_runs"]==0
                line.append(0)
        cells.append(line)
    result["wider_grid"]={p:[k for k,v in zip(TARGETS,row) if v] for p,row in zip(PAIRS,cells)}
    result["replays"]=sum(r["physics_runs"] for r in grid)
    bottom.imshow(cells,aspect="auto",cmap=ListedColormap(["#dfc3b0","#1e7a6b"]),vmin=0,vmax=1)
    for i,line in enumerate(cells):
        for j,v in enumerate(line):
            bottom.text(j,i,"Pass" if v else "> 3°",ha="center",va="center",color="white" if v else "#452c1a")
    bottom.set_yticks([0,1],[f"Port {p[-1]}   {sum(line)}/12" for p,line in zip(PAIRS,cells)])
    bottom.set_xticks(range(12),[k+"\n"+"\n".join(map(str,xyz)) for k,xyz in TARGETS.items()])
    bottom.set(title="Wider right-tip grid: both contact tasks required",xlabel="World target ID and X, Y, Z (mm)")
    fig.savefig(HERE/"comparison.png",dpi=150)
    plt.close(fig)
    write(HERE/"summary.json",result)
    print(result)


if __name__=="__main__":
    main()
