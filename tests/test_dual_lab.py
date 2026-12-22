"""Checks for the desktop lab extension. No need for an external archive."""
from itertools import permutations
import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("coacd")
from scripts.dual_lab import Lab, library
from scripts.lab_api import action


def test_catalog():
    plans = library()["plans"]
    rings = {arm+"-"+a+b+order for arm in ["C7", "R7"]
             for a,b in permutations("ABCD",2) for order in ["01","10"]}
    arcs = {arm+f"-arc{i:02d}" for arm in ["C7", "R7"] for i in [5,6,7,8,13,14,15,16]}
    assert set(plans) == rings | arcs
    for key, plan in plans.items():
        lab = Lab(key)
        assert sum(round(dt*1000) for _,_,steps in lab.timeline for _,_,dt in steps) == plan["ms"]
        assert len(plan["ports"]) == 2 and len(plan["root"]) == 17
        assert all(lab.m.body_jntnum[i] == 1 and lab.m.jnt_type[lab.m.body_jntadr[i]] == 0
                   for i in lab.rings)
        assert lab.m.neq == 0


def test_sessions_and_revision():
    server = SimpleNamespace()
    a = action(server, {"action":"start"})
    b = action(server, {"action":"start", "key":"R7-arc07"})
    assert a["key"] == "C7-BA01" and b["key"] != a["key"]
    assert a["token"] != b["token"]
    msg = dict(action="tick",token=a["token"],revision=0)
    step = action(server,msg)
    assert step["frames"][-1]["ms"] == 200 and step["index"] == 0
    assert len(step["frames"][-1]["transforms"]) == 27
    assert server.labs[b["token"]].ms == 0
    json.dumps(step, allow_nan=False)
    with pytest.raises(LookupError):
        action(server,msg)
    msg.update(action="next",revision=1)
    assert action(server,msg)["index"] == 1
    with pytest.raises(ValueError):
        action(server, dict(action="start",key="C7-AA01"))
    with pytest.raises(ValueError):
        action(server, dict(action="set_pose"))


@pytest.mark.parametrize("key", ["C7-BA01", "R7-arc07"])
def test_physics_matches_reference(key):
    lab = Lab(key)
    while not lab.done:
        lab.step()
    assert lab.result["passed"] and lab.result["checks"]["reference"]
    assert min(lab.retained()) >= .95 and min(lab.lift) > 25
    np.testing.assert_allclose(lab.result["errors"], lab.plan["ref_mm"],atol=1e-7)
    with pytest.raises(ValueError):
        lab.step()

