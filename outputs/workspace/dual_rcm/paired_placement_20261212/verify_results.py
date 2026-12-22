"""Check every paired trial against the stored simulation evidence and render the result matrix."""
from collections import Counter
from itertools import product

from compare import OUT, ROOT, DATA, digest, read, write, score_trial

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np


def main():
    protocol = read(OUT/"protocol.json")
    assert protocol["script_sha256"] == digest(OUT/"compare.py")
    scores = read(OUT/"summary.json")
    rows = read(OUT/"trials.json")
    paths = {(p["pair"], p["task"]): p for p in read(OUT/"geometry.json")}
    cells = {(r["pair"], r["task"], r["yaw_deg"], r["direction"]): r for r in rows}
    order = ("X+","X+Y+","Y+","X-Y+","X-","X-Y-","Y-","X+Y-")
    pairs, tasks, yaws = (protocol[k] for k in ("pairs","tasks","yaws_deg"))
    assert len(rows) == len(cells) and set(cells) == set(product(pairs,tasks,yaws,order))
    assert len(scores) == len(paths) == len(pairs)*len(tasks)
    checks = []
    kinds = ["Geometry rejected","Hold rejected","Replay rejected","Passed"]
    colors = ["#b7bfc9","#c96c4e","#f3b64d","#2b8777"]
    fig, axes = plt.subplots(2,1,figsize=(10,5.8), layout="constrained")
    for task, ax in zip(tasks,axes,strict=True):
        matrix = []
        for pair in pairs:
            path = paths[pair,task]
            assert path["source_plan_sha256"] == digest(DATA/"desktop_pair_holdout"/pair/"long_transfer_16mm/plan.json")
            if path["failure"] is None:
                planfile = OUT/task/pair/"plan.json"
                assert path["plan_sha256"] == digest(planfile)
                baseline = read(OUT/task/pair/"baseline.json")
                assert ROOT/baseline["layouts"]["long_transfer"] == planfile
                assert read(ROOT/baseline["selection"])["ports_m"] == path["ports_m"]
            line, arm_errors, phase_errors = [], [], Counter()
            for yaw, direction in product(yaws,order):
                r = cells[pair,task,yaw,direction]
                np.testing.assert_allclose(r["xy_mm"],3*np.array(protocol["directions"][direction]),atol=1e-12)
                if path["failure"]:
                    assert r["failure"] == path["failure"] and not r["replayed"]
                    code = 0
                elif not r["replayed"]:
                    assert not r["hold_clock_ok"] or r["support_steps"] != r["hold_steps"] or r["platform_steps"] or r["drift_mm"]>1
                    code = 1
                else:
                    assert r["hold_clock_ok"] and r["support_steps"]==r["hold_steps"] and r["platform_steps"]==0 and r["drift_mm"]<=1
                    stages = {s["last"]:s for s in r["history"]}
                    assert set(("close","lift","transfer","open","settle")) <= set(stages)
                    times = [s["time_s"] for s in r["history"]]
                    passed = (r["replay_clock_ok"] and np.all(np.diff(times)>0) and r["jaw_fixture_steps"]==0
                              and score_trial(dict(physics_ran=True,passed=stages["settle"]["placed"],history=r["history"])))
                    if task=="insertion":
                        errors = [abs(stages[s]["right_insertion_mm"]-16) for s in ("lift","transfer")]
                    else:
                        assert set(r["marker_errors_mm"]) == {"lift","transfer"}
                        errors = list(r["marker_errors_mm"].values())
                        passed = passed and max(errors)<=3
                    arm_errors.extend(errors)
                    code = 3 if passed else 2
                    if not passed:
                        for name in ("close","lift","transfer"):
                            if stages[name]["jaws"]!=2:
                                phase_errors[name] += 1
                                break
                assert r["accepted"] == (code==3)
                line.append(code)
            score, = [s for s in scores if s["pair"]==pair and s["task"]==task]
            assert score["passed"]==line.count(3) and score["replayed"]==sum(c>=2 for c in line) and score["total"]==len(line)
            checks.append(dict(**score,counts=dict(zip(kinds,[line.count(i) for i in range(4)])),
                               max_right_tip_stage_error_mm=max(arm_errors,default=None),
                               first_jaw_stage_failures=dict(phase_errors)))
            matrix.append(line)
        ax.imshow(matrix, cmap=ListedColormap(colors),vmin=0,vmax=3,aspect="auto")
        for x in (7.5,15.5):
            ax.axvline(x,color="white",lw=2)
        ax.set_yticks(range(4),[p.replace("_left_right_"," / ") for p in pairs])
        ax.set_xticks(range(24),list(order)*3,fontsize=7,rotation=45)
        for i,yaw in enumerate(yaws):
            ax.text(3.5+8*i,-.66,f"{yaw:+}°",ha="center",fontsize=9)
        ax.set_title("Right tool: "+("16 mm axial insertion" if task=="insertion" else "fixed world marker"),pad=22)
    fig.legend(handles=[Patch(color=c,label=k) for c,k in zip(colors,kinds)],loc="outside lower center", ncol=4)
    fig.savefig(OUT/"paired_trials.png",dpi=160)
    plt.close(fig)
    write(OUT/"verified.json",checks)
    print(f"Verified {len(cells)} unique placement/task cells and {len(paths)} geometry gates")


if __name__=="__main__":
    main()
