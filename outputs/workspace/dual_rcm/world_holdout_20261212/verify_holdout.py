"""Check each trajectory/physics record against the frozen targets, then plot paired outcomes."""
from collections import Counter
from itertools import product

from run_holdout import OUT, PAIRS, read, write, protocol, digest, source
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np


def verify_case(pair, name, spec):
    folder = OUT/pair/name
    row = read(folder/"result.json")
    assert (row["pair"],row["name"]) == (pair,name)
    np.testing.assert_allclose(np.asarray(row["target_m"])*1000,spec["targets_mm"][name],rtol=0,atol=1e-9)
    if row["failure"]:
        assert not row["trials"] and not row["passed"]
        return row
    assert digest(folder/"plan.json")==row["plan_hash"]
    plan=read(folder/"plan.json")
    path, = plan["results"]
    original, = read(source(pair)/"plan.json")["results"]
    assert plan["right_target_m"]==row["target_m"]
    assert path["right_park_q_rad"]==spec["starts"][pair[-1]]["start_q_rad"][1]
    assert all(path[k]==original[k] for k in ("rcm_m","right_rcm_m","start_q_rad"))
    assert row["gap_mm"]>=2 and row["max_angle_deg"]<=3 and row["max_rcm_mm"]<=3
    assert min(row["margins_deg"].values())>=0
    assert [t["object"] for t in row["trials"]]==spec["objects"]
    for trial in row["trials"]:
        history=trial["history"]
        assert [s["last"] for s in history]==[
            "approach","grasp_pose","close","lift","transfer","lower_to_peg","open","retreat","settle"]
        assert set(trial["marker_errors_mm"])=={"lift","transfer"}
        final=history[-1]
        placed=final["seated"] if trial["object"]=="ring" else final["placed"]
        valid=(placed and all(s["jaws"]==2 for s in history[2:5]) and history[3]["lift_mm"]>25
               and final["jaws"]==0 and max(trial["marker_errors_mm"].values())<=3
               and trial["jaw_fixture_steps"]==0 and trial["clock_ok"]
               and np.all(np.diff([s["time_s"] for s in history])>0))
        assert trial["passed"]==valid
    assert row["passed"]==all(t["passed"] for t in row["trials"])
    return row


def summarize(rows):
    selected=[r for r in rows if r["passed"]]
    attempts=[t for r in rows for t in r["trials"]]
    counts=Counter("orientation" if "orientation" in r["failure"] else r["failure"] for r in rows if r["failure"])
    result=dict(targets=len(rows),geometry_passed=sum(not r["failure"] for r in rows),
                passed_ids=[r["name"] for r in selected],geometry_failures=dict(counts),
                replays=len(attempts),replays_passed=sum(t["passed"] for t in attempts))
    if selected:
        result.update(min_gap_mm=min(r["gap_mm"] for r in selected),
                      max_rcm_mm=max(r["max_rcm_mm"] for r in selected),
                      min_left_margin_deg=min(r["margins_deg"]["left"] for r in selected),
                      max_flange_deg=max(r["max_angle_deg"] for r in selected),
                      max_marker_error_mm=max(max(t["marker_errors_mm"].values()) for r in selected for t in r["trials"]))
    return result


def main():
    spec=read(OUT/"protocol.json")
    assert protocol()==spec
    names=list(spec["targets_mm"])
    records={(p,n):verify_case(p,n,spec) for p,n in product(PAIRS,names)}
    assert len(records)==48
    results={p:summarize([records[p,n] for n in names]) for p in PAIRS}
    for left in ("prior","refined"):
        ids4,ids7=[set(results[f"{left}_left_right_{i}"]["passed_ids"]) for i in (4,7)]
        results[left+"_paired"]=dict(both=sorted(ids4&ids7),only4=sorted(ids4-ids7),only7=sorted(ids7-ids4),
                                    neither=sorted(set(names)-ids4-ids7))
    write(OUT/"summary.json",results)
    print(results)
    colors=["#bfc8d2","#db9551","#217766"]
    fig,ax=plt.subplots(figsize=(11,4.3),layout="constrained")
    cells=[]
    for pair in PAIRS:
        line=[]
        for name in names:
            r=records[pair,name]
            line.append(0 if r["failure"] else 2 if r["passed"] else 1)
        cells.append(line)
    ax.imshow(cells,aspect="auto",cmap=ListedColormap(colors),vmin=0,vmax=2)
    for i,line in enumerate(cells):
        for j,value in enumerate(line):
            ax.text(j,i,["Stop","Replay","Pass"][value],ha="center",va="center",fontsize=9,
                    color="white" if value==2 else "#172f42")
    for x in (3.5,7.5):
        ax.axvline(x,color="white",lw=3)
    ax.set_xticks(range(len(names)),[n+"\n"+"\n".join(map(str,spec["targets_mm"][n])) for n in names])
    ax.set_yticks(range(4),[p.replace("_left_right_"," / ")+f"     {sum(v==2 for v in line)}/12"
                             for p,line in zip(PAIRS,cells)])
    ax.set_title("Nominal RCM pairs  |  Long transfer and simultaneous right-tip positioning",pad=12)
    ax.set_xlabel("Target ID and world X, Y, Z (mm)")
    labels=("Geometry rejected","Contact replay failed","Ring and arc both passed")
    fig.legend(handles=[Patch(color=c,label=l) for c,l in zip(colors,labels)],ncol=3,
               loc="outside lower center",frameon=False)
    fig.savefig(OUT/"paired_targets.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    main()
