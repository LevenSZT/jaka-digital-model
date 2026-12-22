"""Map two virtual ports on a narrow sampled strip around the two archived markers."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.check_desktop_right_targets import MARKERS, OUT as ORIGINAL, evaluate, replay
from scripts.compare_desktop_ports import write

OUT = ORIGINAL.with_name("desktop_marker_strip")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", choices=("nominal", "long_transfer"), default="nominal")
    layout = parser.parse_args().layout
    output = OUT if layout == "nominal" else OUT.with_name("desktop_marker_strip_long_transfer")
    near = np.array(MARKERS["near"])
    delta = np.array(MARKERS["lateral"]) - near
    transverse = np.array([-delta[1], delta[0], 0])
    transverse /= np.linalg.norm(transverse)
    # One extra column before the near marker tests whether port 4 recovers.
    coordinates = {}
    markers = {}
    for column in range(-1, 5):
        for offset in (-2, 0, 2):
            key = f"column_{column}_offset_{offset}"
            coordinates[key] = [column, offset]
            markers[key] = (near + delta * column / 4 + transverse * offset / 1000).tolist()
    pairs = [f"right_{port}_opposed_y7" for port in (4, 7)]
    jobs = [(pair, key) for pair in pairs for key in markers]
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(partial(evaluate, markers=markers, output=output, geometry_only=True, layout=layout), jobs))
    for pair in pairs:
        passed = [r for r in results if r["pair"] == pair and r["failure"] is None]
        if passed:
            boundary = max(passed, key=lambda r: r["max_angle_deg"])
            boundary["trials"] = replay(output / pair / boundary["marker"], layout, np.array(boundary["target_m"]))
    spacing = float(np.linalg.norm(delta) * 250)
    write(output/"comparison.json", dict(column_spacing_mm=spacing, transverse_unit_world=transverse.tolist(),
          anchors_m=MARKERS, coordinates_column_and_offset_mm=coordinates, orientation_limit_deg=3,
          joint_step_deg=1, clearance_mm=2, layout=layout, condition="opposed_y7",
          replay_selection="Largest sampled flange angle among passing paths per candidate", results=results))
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(8, 5), layout="constrained", sharex=True)
    for ax, pair in zip(axes, pairs):
        for row in results:
            if row["pair"] != pair:
                continue
            col, offset = coordinates[row["marker"]]
            passed = row["failure"] is None
            ax.scatter(col*spacing, offset, marker="o" if passed else "x", s=70,
                       color="#20735d" if passed else "#bd4d32")
            if row["trials"]:
                ax.scatter(col*spacing, offset, marker="s", s=190, facecolors="none", edgecolors="black")
        ax.set(title=pair.replace("_", " "), yticks=[-2,0,2], ylabel="Cross-track (mm)", ylim=(-3,3))
    axes[-1].set_xticks([c*spacing for c in range(-1,5)], [f"{c*spacing:.1f}" for c in range(-1,5)])
    axes[-1].set_xlabel("Distance from near marker toward lateral marker (mm)")
    fig.suptitle(f"{layout.replace('_', ' ')}: circle = passed, cross = failed, box = replay")
    fig.savefig(output/"sampled_targets.png", dpi=160)
    plt.close(fig)
    if layout == "long_transfer":
        nominal = json.loads((OUT/"comparison.json").read_bytes())
        reference = {(r["pair"], r["marker"]): r for r in nominal["results"]}
        if set(reference) != set(jobs):
            raise ValueError("Nominal report has a different marker set")
        paired = []
        for row in results:
            prev = reference[row["pair"], row["marker"]]
            if prev["target_m"] != row["target_m"]:
                raise ValueError("World coordinates differ between layouts")
            paired.append(dict(pair=row["pair"], marker=row["marker"], target_m=row["target_m"],
                               nominal_passed=prev["failure"] is None, long_transfer_passed=row["failure"] is None))
        write(output/"paired_layouts.json", paired)


if __name__ == "__main__":
    main()
