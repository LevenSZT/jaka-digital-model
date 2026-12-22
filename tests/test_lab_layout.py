"""Layout input boundaries, independent geometry checks and complete replay."""
from types import SimpleNamespace
import json

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("coacd")
pytest.importorskip("fcl")
from scripts.dual_lab import Lab, library, model
from scripts.lab_api import action
from scripts.lab_layout import Chain, PortStudy, Rejected, offsets, shift


def test_layout_constraints():
    for value in ([6,0,0], [0,-6,0], [0,0,0.5], [False,1,2], [], None, "100"):
        with pytest.raises(Rejected):
            offsets(value)
    with pytest.raises(Rejected):
        Lab("C7-arc07", [1,0,0])
    with pytest.raises(ValueError):
        action(SimpleNamespace(), dict(action="plan"))
    with pytest.raises(ValueError):
        action(SimpleNamespace(), dict(action="start", layout_mm=[1,0,0]))
    assert Lab(layout_mm=[0,0,0]).plan["trace_hash"] == Lab().plan["trace_hash"]


def test_board_and_post_offsets_are_distinct():
    for name in "ABCD":
        peg = "peg"+name
        np.testing.assert_allclose(model("rings_-5").geom(peg).pos-model("rings").geom(peg).pos,
                                   [0., -.005, 0.], atol=1e-12)
    u = shift("transfer", 13, [2,-1,4])
    np.testing.assert_allclose(u[[0,-1]], [[.002,-.001,0],[.002,.003,0]])
    assert not shift("depart", 2, [1,1,1]).any()


def test_urdf_kinematics_against_reference():
    p = library()["plans"]["C7-BA01"]
    s = PortStudy()
    q = np.array(p["root"])
    x = np.array(library()["poses"][p["steps"][4][3][5]][0])
    s.config["arms"]["left"]["instrument"].update(q=x[6:11].tolist(), gripper_opening=1.)
    for i, (name, sl) in enumerate([("left", slice(0,6)), ("right", slice(11,17))]):
        port = np.array(p["ports"][i])
        chain = Chain(s, name, q[sl], port)
        g = s.geometry(name, x[sl])
        actual = chain.ratios(x[None, sl], np.asarray([g["tip"]]))[0]
        assert actual == pytest.approx(s.task_condition(name,x[sl],port), abs=1e-6)
        if i == 0:
            from scripts.check_left_ring_physics import wrist_pose
            goal = wrist_pose(s.state, x[:11])
            tip, R, e = chain.pose(x[None,:11])
            np.testing.assert_allclose(tip[0], goal[:3,:3]@chain.grip + goal[:3,3], atol=1e-9)
            np.testing.assert_allclose(R[0], goal[:3,:3], atol=1e-9)
            assert np.linalg.norm(e) == pytest.approx(s.kinematics(name,x[sl],port)[1]["rcm_m"])


def test_replan_and_run_without_reference():
    server = SimpleNamespace()
    request = dict(action="plan", key="C7-BA01", layout_mm=[1,0,2])
    data = action(server, request)
    json.dumps(data, allow_nan=False)
    lab = server.labs[data["token"]]
    stats = data["plan"]["preflight"]
    assert stats["samples"] > 1000 and stats["gap_mm"] >= 2
    assert stats["min_ratio"] >= .01 and stats["max_rcm_mm"] <= 3
    assert stats["min_rod_mm"] > 0
    np.testing.assert_allclose(lab.targets[:,1], [.047,.047])
    np.testing.assert_allclose(np.array(lab.plan["H"])[:3,3],[.0035,-.0625,-.0025])
    assert "trace_hash" not in lab.plan
    with pytest.raises(Rejected):
        action(server, dict(request, layout_mm=[9,0,0], token=data["token"]))
    assert server.labs[data["token"]] is lab
    while not lab.done:
        lab.step()
    assert lab.result["passed"] and "reference" not in lab.result["checks"]
    assert lab.result["checks"]["geometry"] and max(lab.result["errors"]) < 1
    assert lab.ms == lab.plan["ms"]
    assert Lab().plan["xml"] == "rings"


def test_collision_retry_stops_after_second_rejection(monkeypatch):
    from scripts import lab_layout
    attempts = []

    def blocked(key, delta, retry):
        attempts.append(retry)
        raise lab_layout.ClearanceCollision("pegC", "2 / retreat")

    monkeypatch.setattr(lab_layout, "build", blocked)
    with pytest.raises(Rejected, match="仍未通过"):
        lab_layout.replan.__wrapped__("C7-AC10", (4, -3, -2))
    assert attempts == [None, "2 / retreat"]

