import numpy as np
import pytest

from latency import PAIRS, POLICIES, Pair, GUARDS, action, decide
from review_latency import observe, trajectory, FIXED, verify_same_tick
from adaptive import p


def rows(us):
    n = 1000//us
    a = np.zeros((100*n, 14))
    a[:,0] = 2.
    a[:,3] = 23.1 + np.arange(len(a))/len(a)
    a[:,4] = -22.9
    a[:,13] = 2.9
    return a


def test_matrix():
    assert GUARDS == (6,7,9,10)
    assert len(set(p.name(mode) for p in PAIRS for mode in POLICIES)) == len(PAIRS)*2 == 26
    assert {p.seed for p in PAIRS if p.seed} == {2301,2302,2303}


@pytest.mark.parametrize('us', [25,50,100])
@pytest.mark.parametrize('lag', [0,5,10,15,18,20])
def test_only_received_samples(us, lag):
    t = 1000//us
    a = rows(us)
    cut = 70*t
    pair = Pair(1, lag)
    for mode in POLICIES:
        decision, xy, meta = observe(a, cut, us, pair, mode)
        end = cut if mode == 'aligned' else cut-lag*t
        assert decision >= end+lag*t and decision % (5*t) == 0
        assert meta['observation_end_ms']*t == end-cut
        assert xy == action(a[end-40*t:end], us, 'vector')[0]
        b = a.copy()
        b[end:] = np.nan
        assert observe(b, cut, us, pair, mode) == (decision, xy, meta)
        b[end-1,0] = 1.
        assert observe(b, cut, us, pair, mode)[1] == (0.,0.)


def test_noise_is_paired_and_reproducible():
    h = rows(100)[:400]
    before = h.copy()
    pair = Pair(1,10,2301)
    x = decide(h,100,pair,'aligned')
    assert x == decide(h,100,pair,'aligned')
    assert x[0] == decide(h,100,pair,'stale')[0]
    assert x[0] != decide(h,100,Pair(1,10,2302),'aligned')[0]
    np.testing.assert_array_equal(h, before)


def test_delayed_motion_preserves_executed_ticks():
    args = ('C7', 1.1, .418, 180, FIXED, 8, (4,4))
    base = trajectory(*args)
    late = trajectory(*args, lower_x=-3., lower_y=-2.5, lower_wait_ms=20)
    direct = trajectory(*args, lower_x=-3., lower_y=-2.5)
    end = base[2].index('lower')+4
    for field in (0,1):
        np.testing.assert_array_equal(base[field][:end+1], late[field][:end+1])
        assert not np.array_equal(base[field][end+1], late[field][end+1])
        release = base[2].index('release')
        np.testing.assert_array_equal(late[field][release:], direct[field][release:])
    for field in (2,3,4):
        np.testing.assert_array_equal(base[field], late[field])


@pytest.mark.parametrize('wait', [-5,3,180])
def test_invalid_schedule(wait):
    with pytest.raises(ValueError, match='planning tick'):
        trajectory('C7',1.1,.418,180,FIXED,8,(4,4),lower_wait_ms=wait)


def test_invalid_history_and_callback():
    with pytest.raises(ValueError, match='not yet available'):
        observe(rows(100), 100, 100, Pair(1,18), 'stale')
    path = (None,None,['approach']*20+['lower']*36,None,None)
    with pytest.raises(ValueError, match='delayed lowering'):
        p.study.trial('C7','old',.0001,.8,.418,{},trajectory=path,lower_wait_ms=10)
    with pytest.raises(ValueError, match='delayed lowering'):
        p.study.trial('C7','old',.0001,.8,.418,{},trajectory=path,
                      lower_plan=lambda h: None,observation_age_ms=150)


@pytest.mark.parametrize("filename, key", [("physics.npz", "rows"), ("path.npz", "Q")])
def test_same_tick_archive(tmp_path, filename, key):
    pairs = []
    for lag in (18, 20):
        target = tmp_path / str(lag)
        target.mkdir()
        np.savez(target / "physics.npz", rows=[1, 2])
        np.savez(target / "path.npz", Q=[1, 2])
        pairs.append(dict(case=1, lag_ms=lag, aligned=target.name))
    verify_same_tick(tmp_path, pairs)
    with pytest.raises(ValueError, match="Missing"):
        verify_same_tick(tmp_path, pairs[:1])
    np.savez(tmp_path / "20" / filename, **{key: [1, 3]})
    with pytest.raises(ValueError, match="identical aligned"):
        verify_same_tick(tmp_path, pairs)
