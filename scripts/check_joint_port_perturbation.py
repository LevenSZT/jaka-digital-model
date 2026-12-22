"""Compare the original and refined left RCM on fresh paired trajectories."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.compare_dual_rcm import APPROACH_OFFSETS_MM, ARMS, PortStudy, evaluate

OUT = ROOT / "outputs/workspace/dual_rcm"
# New XYZ centers and bilateral separations, in mm, relative to the task center.
LAYOUTS = (
    (-22, -8, -19, 64), (-8, 8, 5, 80), (7, -7, -4, 66),
    (19, 7, 9, 76), (26, -5, -16, 62), (-16, 6, -8, 78),
)
# Each row gives the requested Y/Z shift on both sides, before projection.
SCENARIOS = (
    ("nominal", (0, 0), (0, 0)),
    ("shared_y_pos2", (2, 0), (2, 0)),
    ("shared_z_pos2", (0, 2), (0, 2)),
    ("shared_y_pos5", (5, 0), (5, 0)),
    ("shared_z_pos5", (0, 5), (0, 5)),
    ("shared_y_neg5", (-5, 0), (-5, 0)),
    ("opposed_y5", (5, 0), (-5, 0)),
    ("opposed_z5", (0, -5), (0, 5)),
    ("diagonal", (3, 4), (-3, -4)),
)
# Held back until the shared retry rule was fixed. Includes closer spacing.
CHALLENGE_LAYOUTS = (
    (-26,-10,-21,58), (-18,10,-22,60), (-7,-11,14,72),
    (14,11,-12,56), (24,-9,13,68), (30,5,-18,61),
)

# Fixed before running the matched four-pair comparison. Units are mm.
FACTORIAL_LAYOUTS = (
    (-21, 4, 11, 63), (-12, -6, -16, 74), (3, 9, -19, 59),
    (11, -8, 8, 71), (22, 3, -6, 65), (27, -4, 4, 77),
)


def matched_pairs(old, refined, archive):
    right_four = next(p for p in archive["pairs"] if (p["right"], p["right_seed"]) == (3, 0))
    return {
        f"{left_name}_right_{right_id}": {
            key: [left[key][0], right[key][1]] for key in ("ports_m", "start_q_rad")
        }
        for left_name, left in (("prior_left", old), ("refined_left", refined))
        for right_id, right in ((4, right_four), (7, old))
    }


def evaluate_case(job):
    name, pair, (scenario, left, right), layouts, retry = job
    study = PortStudy()
    ports = np.array(pair["ports_m"])
    start = np.array(pair["start_q_rad"])
    original = ports.copy()
    targets = []
    for x, y, z, separation in layouts:
        center = np.array([-.710, 0., -.345]) + np.array([x, y, z]) / 1000
        offset = np.array([0., separation / 2000, 0.])
        targets.append(np.array([center - offset, center + offset]))
    data = dict(candidate=name, scenario=scenario, requested_yz_mm=[left, right])
    for index, (arm, shift) in enumerate(zip(ARMS, (left, right))):
        if shift == (0, 0):
            continue
        ports[index] = study.surface(study.local(ports[index] + np.array([0., *shift]) / 1000))
        tip = study.geometry(arm, start[index])["tip"]
        solution = study.solve(arm, start[index], tip, ports[index], 96)
        if not solution.success:
            return dict(**data, start_failure=f"{arm}:ik", passed=0, total=len(targets), samples=[])
        start[index] = solution.q
    data.update(actual_shift_mm=(1000*np.linalg.norm(ports-original, axis=1)).tolist(),
                ports_m=ports.tolist(), start_q_rad=start.tolist())
    result = evaluate(study, dict(ports_m=ports, start_q_rad=start), targets,
                      clearance=.002, angle=1, retreat=True, waypoint_step=.006,retry=retry)
    return dict(**data, **result)


def summarize(rows):
    accepted = [sample for row in rows for sample in row["samples"] if sample["failure"] is None]
    failures = Counter(sample["failure"] for row in rows for sample in row["samples"] if sample["failure"])
    for row in rows:
        if row.get("start_failure"):
            failures[row["start_failure"]] += row["total"]
    direct = sum(s.get("direct_failure",s["failure"]) is None for row in rows for s in row["samples"])
    passed = sum(row["passed"] for row in rows)
    return dict(direct_passed=direct, rescued=passed-direct, passed=passed,
                retry_attempts=sum(len(s.get("retry_attempts",[])) for row in rows for s in row["samples"]),
                total=sum(row["total"] for row in rows),
                fully_passed_scenarios=sum(row["passed"] == row["total"] for row in rows),
                worst_case_passed=min(row["passed"] for row in rows),
                min_arm_gap_mm=min((1000*s["inter_arm_gap_m"] for s in accepted), default=None),
                max_sampled_rcm_mm=max((1000*s["rcm_m"] for s in accepted), default=None),
                max_endpoint_error_mm=max((1000*s["endpoint_tip_error_m"] for s in accepted), default=None),
                failures=dict(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--retry",action="store_true")
    design = parser.add_mutually_exclusive_group()
    design.add_argument("--challenge",action="store_true")
    design.add_argument("--factorial",action="store_true",
                        help="Cross two left ports and two archived right port/postures on six new layouts.")
    args = parser.parse_args()
    source = json.loads((OUT/"refined_paths.json").read_text(encoding="utf-8"))
    old = next(p for p in source["pairs"] if (p["right"],p["right_seed"]) == (6,1))
    refined = json.loads((OUT/"left_refinement_validation.json").read_text(encoding="utf-8"))
    pairs = {"prior_left": old, "refined_left": refined}
    layouts = CHALLENGE_LAYOUTS if args.challenge else LAYOUTS
    scenarios = SCENARIOS if not args.challenge else [SCENARIOS[i] for i in (0,3,4,6,8)]
    if args.factorial:
        pairs = matched_pairs(old, refined, source)
        layouts = FACTORIAL_LAYOUTS
        scenarios = [SCENARIOS[i] for i in (0,3,4,6,8)]
    jobs = [(name, pair, scenario, layouts,args.retry) for scenario in scenarios for name, pair in pairs.items()]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(evaluate_case, jobs):
            rows.append(row)
            print(row["candidate"], row["scenario"], row["passed"], row["total"], flush=True)
    summary = {name: summarize([r for r in rows if r["candidate"] == name]) for name in pairs}
    suffix = ("_factorial" if args.factorial else "_challenge" if args.challenge else "") + ("_retry" if args.retry else "")
    (OUT/f"joint_port_perturbation{suffix}.json").write_text(json.dumps(dict(
        summary=summary, target_offsets_xyz_and_separation_mm=layouts, waypoint_mm=6,
        retry_offsets_mm=APPROACH_OFFSETS_MM if args.retry else [],
        joint_step_deg=1, clearance_mm=2, candidates={name:pair["ports_m"] for name,pair in pairs.items()},
        candidate_starts_rad={name:pair["start_q_rad"] for name,pair in pairs.items()},
        rows=rows), indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
