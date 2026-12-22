"""Local flex/CAD replay regressions. End-to-end runs are archived separately."""
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("coacd")
from scripts.check_patch_pick import build, trial
from scripts.export_patch_pick import geometry

ROOT = Path(__file__).resolve().parents[1]


def test_replay_geometry_and_control():
    data = json.loads((ROOT/"webxr/pick.json").read_text())
    m = build()
    assert m.neq == 0 and m.nu == 2 and m.nflexvert == 49
    assert m.nexclude == 1
    assert np.all(m.flex_vertbodyid > 0)
    for key, value in geometry(m).items():
        assert value == data[key]
    assert len(data["cases"]) == 5
    for name, run in data["cases"].items():
        frames = run["frames"]
        assert [f["t"] for f in frames] == list(range(5,1181,5))
        assert all(len(f["xyz"]) == 49 and len(f["transforms"]) == 2 for f in frames)
        assert run["result"]["passed"] == (name in ("half_step","nominal"))
        assert all(f["row"][1] == 0 for f in frames)
    assert data["cases"]["no_close"]["result"]["checks"]["closed"] is False


def test_patch_pick_nominal():
    result, frames, _ = trial()
    assert result["passed"]
    assert result["peak_overlap_mm"] < .4
    assert result["lift_mm"] > 25
    assert result["travel_mm"] > 20
    assert result["phase"]["rest"]["last_jaws"] == 0
    assert all(result["phase"][k]["dual"] > .95 for k in ("lift", "transfer", "lower"))
    saved = json.loads((ROOT/"webxr/pick.json").read_text())["cases"]["nominal"]
    np.testing.assert_allclose(result["end_mm"], saved["result"]["end_mm"], atol=.01)
    np.testing.assert_allclose(frames[-1]["xyz"], saved["frames"][-1]["xyz"], atol=.01)

