"""Evaluate the locked virtual fixture on previously unselected placements."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.check_arc_support_upgrade import evaluate as evaluate_support, Contacts
from scripts.check_pickup_correction import evaluate as evaluate_correction
from scripts.check_prepared_ring import inputs
from scripts.compare_desktop_ports import write


def key(row):
    return row["yaw_deg"], row["label"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="Reuse the completed fixed-path holdout report.")
    args = parser.parse_args()
    folder, prep, case, _ = inputs()
    out = folder/"arc_support_holdout"
    selected = json.loads((folder/"arc_support_upgrade/outward/comparison.json").read_bytes())["results"]
    excluded = {key(r) for r in selected}
    reference = {r["yaw_deg"]:r["replay"]["pose_after_preparation"] for r in selected if r["label"]=="center"}
    prior = json.loads((folder/"placement/comparison.json").read_bytes())["trials"]
    trials = [r for r in prior if r["yaw_deg"] is not None and key(r) not in excluded]
    formerly_blocked = {key(r) for r in json.loads((folder/"arc_contact_audit/geometry_comparison.json").read_bytes())}
    jobs = [(dict(replay=r, yaw_deg=r["yaw_deg"],label=r["label"]),3.2,55,prep,case,out) for r in trials]
    with ProcessPoolExecutor(max_workers=4) as pool:
        if args.resume:
            results = json.loads((out/"fixed_paths.json").read_bytes())
            if (len(results) != len(trials) or {key(r) for r in results} != {key(r) for r in trials}
                    or any(r["support_radius_mm"] != 3.2 or r["inner_angle_deg"] != 55 for r in results)):
                raise ValueError("Saved report does not match the locked holdout")
        else:
            results = list(pool.map(evaluate_support, jobs))
            for r, old in zip(results,trials,strict=True):
                r["previous_task_passed"] = old["passed"]
            write(out/"fixed_paths.json", results)
        replans = []
        for r in results:
            if key(r) in formerly_blocked:
                live = dict(r["replay"],label=r["label"])
                replans.append((live,reference[r["yaw_deg"]],prep,case,ROOT/live["baseline_file"],out/"replanned"))
        if {key(job[0]) for job in replans} != formerly_blocked:
            raise ValueError("Missing matching rejected geometry case")
        corrected = list(pool.map(replan, replans))
    write(out/"replanned.json", corrected)
    summarize(out, results, corrected)


def summarize(out, results, corrected):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    groups = {
        "2 mm": [r for r in results if r["label"].startswith(("X","Y")) and r["label"].endswith("2")],
        "4 mm": [r for r in results if r["label"].startswith(("X","Y")) and r["label"].endswith("4")],
        "10°": [r for r in results if r["label"].startswith("yaw")],
    }
    if sum(map(len,groups.values())) != len(results):
        raise ValueError("Unclassified placement in holdout")
    counts = {label:dict(total=len(rows), stable=sum(r["stable_on_support"] for r in rows),
                         passed=sum(r["accepted"] for r in rows),
                         old_task_passed=sum(r["previous_task_passed"] for r in rows))
              for label,rows in groups.items()}
    fixed = {key(r):r for r in results}
    accepted = [r for r in corrected if r["passed"] and r["jaw_fixture_ticks"]==0
                and fixed[key(r)]["stable_on_support"]]
    def short_preparation(r):
        seam = r["replay"]["seam"]
        return abs(seam["start_task_at_s"] - .4 - seam["prep_duration_s"]) > .0005
    unstable = [dict(yaw_deg=r["yaw_deg"],label=r["label"]) for r in results if short_preparation(r)]
    write(out/"summary.json",dict(groups=counts, corrected_accepted=len(accepted), inconsistent_preparation_clock=unstable,
          newly_accepted_after_replanning=sum(not fixed[key(r)]["accepted"] for r in accepted),
          corrected_geometry_failures=dict(Counter("/".join(r["geometry_failure"]) for r in corrected
                                                   if r["geometry_failure"]))))
    fig,ax = plt.subplots(figsize=(7,3.5),layout="constrained")
    for i,(label,c) in enumerate(counts.items()):
        for shift,field,color in ((-.18,"stable","#4a7f89"),(.18,"passed","#ce8548")):
            ax.bar(i+shift,c[field],width=.32,color=color,label=field if i==0 else None)
            ax.text(i+shift,c[field]+.12,str(c[field]),ha="center")
    ax.set_xticks(range(len(counts)),[f"{k} (n={c['total']})" for k,c in counts.items()])
    ax.set(ylabel="Number of placements",title="Locked fixture: held-out placements")
    ax.set_ylim(0,max(c["total"] for c in counts.values())+2)
    ax.legend()
    fig.savefig(out/"holdout.png",dpi=150)
    plt.close(fig)


def replan(job):
    contacts = Contacts()
    result = evaluate_correction(job,arc_geometry=True,observe_step=contacts)
    result["jaw_fixture_ticks"] = contacts.jaw_fixture_steps if result["replay"] else None
    return result


if __name__=="__main__":
    main()
