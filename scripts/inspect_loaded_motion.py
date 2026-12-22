"""Read a dual-ring recording without starting the simulator or changing it.

From the project root: python -m scripts.inspect_loaded_motion PATH [PATH ...]
Each PATH contains path.json and motion.npz from a single complete replay.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pico_teleop.sim.loaded_motion import ARMS, WRIST, interval_motion


def timeline(folder: Path, doc: dict):
    """Reconstruct command knot times from the simulator phase end indices."""
    with np.load(folder / "motion.npz", allow_pickle=False) as archive:
        trace, phases = archive["trace"], archive["phases"]
    if not np.isfinite(trace).all() or np.any(np.diff(trace[:, 0]) <= 0):
        raise ValueError("Invalid replay clock or non-finite observation")
    ends = phases[:, 2].astype(int)
    if ends[0] < 0 or ends[-1] != len(trace) - 1 or np.any(np.diff(ends) <= 0):
        raise ValueError("Incomplete or non-monotone phase boundaries")
    cycles = doc["cycles"]
    last = np.asarray(cycles[int(phases[0, 0])]["paths"][0][1][0])
    commands = {}
    for i, cycle in enumerate(cycles):
        for name, q, dt, opening in cycle["paths"]:
            if (i, name) in commands or dt <= 0 or len(q) < 2:
                raise ValueError("Invalid or duplicate motion stage")
            commands[i, name] = iter(zip(q, q[1:]))
    positions = [last]
    labels = []
    for lane, name, _ in phases:
        if name not in ("start", "open", "close", "settle"):
            step = next(commands[int(lane), name], None)
            if step is None or not np.allclose(last, step[0], rtol=0, atol=1e-9):
                raise ValueError(f"Missing command or discontinuity at {lane}/{name}")
            last = step[1]
        positions.append(last)
        labels.append(str(lane) + name)
    if any(next(it, None) is not None for it in commands.values()):
        raise ValueError("Unplayed command")
    t = np.r_[0., trace[ends, 0]]
    v, a = interval_motion(t, positions)
    return t, np.rad2deg(v), np.rad2deg(a), labels, trace


def inspect(folder: Path) -> dict:
    doc = json.loads((folder / "path.json").read_text(encoding="utf-8-sig"))
    t, v, a, labels, _ = timeline(folder, doc)
    names = [f"{p}{j+1}" for p, n in (("L", 6), ("W", 5), ("R", 6)) for j in range(n)]
    result = {"folder": str(folder), "duration_s": float(t[-1])}
    for group, indices in (("arms", ARMS), ("wrist", WRIST)):
        block = np.abs(a[:, indices])
        i, j = np.unravel_index(block.argmax(), block.shape)
        k = indices[j]
        result[group] = dict(joint=names[k], time_s=float(t[i+1]),
                             stages=labels[i:i+2], speed_deg_s=v[i:i+2, k].tolist(),
                             estimated_peak_deg_s2=float(block[i, j]))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps([inspect(path) for path in args.paths], ensure_ascii=False, indent=2))

