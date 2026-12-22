"""Local offsets, fixture motion, proximity reading and material prototype."""
from copy import deepcopy
import json

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("coacd")
pytest.importorskip("fcl")
from scripts.dual_lab import Lab, library, model, object_key, object_offsets, mj
from scripts.lab_layout import offsets, Rejected, place_objects, shift
from scripts.benchmark_lab_objects import cases
from scripts.check_flexible_patch import drop


def test_offsets_and_independent_assets():
    v = [2,-1,1, 1,0, -3,-1, 0,2, 1,-2, 3,-2, 2,1]
    assert offsets(v) == tuple(v)
    for invalid in [v[:-1], v+[0], v[:-1]+[6], v[:-1]+[False]]:
        with pytest.raises(Rejected):
            offsets(invalid)
    assert object_offsets("objects_2") is None
    assert object_offsets("objects_"+"_".join(["6"]*13)) is None
    m = model(object_key(v))
    stock = model("rings")
    for i in range(2):
        delta = np.r_[v[11+i*2:13+i*2], 0]*.001
        name = f"ring{i}"
        np.testing.assert_allclose(m.body(name).pos-stock.body(name).pos, delta, atol=1e-10)
        for k in range(3):
            g = f"support{k}{i}"
            np.testing.assert_allclose(m.geom(g).pos-stock.geom(g).pos, delta, atol=1e-10)
    np.testing.assert_allclose(m.geom("pegB").pos, [-.776,.045,-.362])
    np.testing.assert_allclose(stock.geom("pegB").pos, [-.773,.045,-.362])
    np.testing.assert_allclose(shift("transfer",9,v,0,"B")[[0,-1]],
                               [[.005,-.003,0],[-.001,-.001,0]],atol=1e-10)


def test_landing_spacing_and_no_target_rewrite():
    jobs = list(cases(14021,8,3))
    assert jobs == list(cases(14021,8,3))
    assert len(jobs)==16
    for a,b in zip(jobs[::2],jobs[1::2]):
        assert a["key"][2:]==b["key"][2:] and a["layout_mm"]==b["layout_mm"]
    for index in (4,5):
        job = jobs[index*2]
        plan = deepcopy(library()["plans"][job["key"]])
        m = model(object_key(job["layout_mm"]))
        if index == 5:
            with pytest.raises(Rejected,match="34 mm"):
                place_objects(plan,m)
        else:
            place_objects(plan,m)
            np.testing.assert_allclose(plan["release_bias_mm"], [[.6,0],[-.6,0]], atol=1e-9)
            np.testing.assert_allclose(plan["lanes"][0]["peg"][:2],m.geom("pegC").pos[:2])


def test_clearance_against_exhaustive_query():
    lab = Lab()
    assert lab.clearance(lab.preview) is None
    while not lab.done and (not lab.history or lab.history[-1]["phase"] != "lower_to_peg"):
        lab.step()
    found = lab.clearance(lab.d)
    distances = [mj.mj_geomDistance(lab.m,lab.d,int(a),int(b),.005,None)
                 for a in lab.jaw_geoms for b in lab.obstacles]
    assert min(distances)<.005 and found
    assert found["mm"] == pytest.approx(1000*min(distances), abs=1e-7)
    json.dumps(found, allow_nan=False)


def test_arc_orientation_at_rest():
    lab = Lab("C7-arc07")
    f = lab.step()[-1]
    assert f["orientation"]["yaw_deg"] == pytest.approx([0.,0.], abs=1e-7)
    assert max(f["orientation"]["tilt_deg"]) < 1e-4
    assert f["clearance"] is None


def test_flexible_patch_drop():
    stats, xyz = drop(True)
    assert stats["passed"] and xyz.shape == (81,121,3)
    assert "support00" in stats["contacts"]
    assert stats["lowest_vertex_mm"] >= 0

