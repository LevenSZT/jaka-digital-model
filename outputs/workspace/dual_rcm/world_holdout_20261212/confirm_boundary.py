"""Repeat the feasible off-center cases at the two markers distinguishing the nominal starts."""
from concurrent.futures import ProcessPoolExecutor
import run_holdout as experiment
from run_holdout import OUT, DATA, read, write


def confirm(row):
    archive=read(DATA/"matched_right_postures.json")
    pair,seed=row["pair"],row["seed"]
    spec=read(OUT/"protocol.json")
    spec["starts"][pair[-1]]=archive["starts"][f"{pair}_seed_{seed}"]
    experiment.OUT=OUT/"boundary"/f"seed_{seed}"
    result=experiment.run_case(pair,row["name"],spec)
    assert not result["failure"] and abs(result["max_angle_deg"]-row["max_angle_deg"])<1e-8
    return dict(pair=pair,seed=seed,name=row["name"],passed=result["passed"],
                angle_deg=result["max_angle_deg"],trials=[t["passed"] for t in result["trials"]])


if __name__=="__main__":
    records=read(OUT/"start_sensitivity.json")["rows"]
    assert len({(r["pair"],r["seed"],r["name"]) for r in records})==len(records)==72
    markers=read(OUT/"summary.json")["refined_paired"]["only7"]
    cases=[r for r in records if r["name"] in markers and not r["failure"] and not r["reused"]]
    with ProcessPoolExecutor(max_workers=4) as pool:
        results=list(pool.map(confirm,cases))
    write(OUT/"boundary.json",results)
    print(results)
