"""Compare matched left-workspace scans and show where reachable points change."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scans", type=Path, nargs=3, metavar="SCAN_FOLDER",
                        help="Configured, earlier and refined left port, in that order")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    labels = ("Configured", "Earlier candidate", "Refined candidate")
    fig = plt.figure(figsize=(13, 5))
    fig.subplots_adjust(left=.01, right=.97, bottom=.13, top=.84, wspace=.08)
    baseline = None
    previous_meta = None
    for idx, (folder,label) in enumerate(zip(args.scans, labels), 1):
        data = json.loads((folder/"left_workspace.json").read_text(encoding="utf-8"))
        meta = data["metadata"]
        settings = {k:meta.get(k) for k in ("step_m", "target_bounds_world_mm", "tip_tolerance_m",
                   "rcm_tolerance_m", "ik_max_iters", "collision_clearance_m", "port_radius_m",
                   "path_step_rad", "waypoint_step_m", "config_path", "joint_state_path")}
        rows = sorted(data["samples"],key=lambda r:r["sample_index"])
        xyz = np.array([[r["target_"+a+"_m"] for a in "xyz"] for r in rows])*1000
        ok = np.array([r["reachable"] for r in rows])
        if baseline is None:
            baseline, previous_meta = xyz, settings
        if not np.array_equal(baseline,xyz) or settings != previous_meta:
            raise ValueError("Grid or scan settings differ")
        ax = fig.add_subplot(1,3,idx,projection="3d")
        ax.scatter(*xyz[~ok].T,c="#83878a",s=7,alpha=.28,label="Unreached")
        ax.scatter(*xyz[ok].T,c="#16679b",s=12,alpha=.75,label="Reached")
        ax.set(xlabel="X (mm)",ylabel="Y (mm)",zlabel="Z (mm)",
               title=f"{label}\n{sum(ok)} / {len(ok)} ({ok.mean():.1%})")
        ax.set_box_aspect(np.ptp(xyz,axis=0))
        for axis, coords in zip((ax.set_xlim,ax.set_ylim,ax.set_zlim),xyz.T):
            axis(coords.min()-2,coords.max()+2)
        ax.view_init(elev=21,azim=-58)
    fig.suptitle(f"Left tip reachability   |   {1000*settings['step_m']:g} mm grid")
    fig.legend(*ax.get_legend_handles_labels(),loc="lower center",ncol=2,frameon=False)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output,dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
