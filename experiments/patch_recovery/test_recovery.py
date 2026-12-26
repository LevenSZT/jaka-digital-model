import numpy as np
import pytest
from recovery import FAULTS, PRESETS, MOVES, decide, choose, packets, received
from trials import freeze, validate_design
from online import Recovery
from review30 import independent
from bench30 import RecoveryStation
import online


def samples(slip):
    h = np.zeros((400,14))
    h[:,0] = 2
    h[:,13] = slip
    return h


@pytest.mark.parametrize('key', FAULTS)
def test_delivery(key):
    stream = packets(PRESETS[key])
    p = received(stream)
    assert p['seq'] == 7 and p['arrival'] <= 15000
    expected = independent(samples(3.1), p, 3002)
    assert choose(samples(3.1), stream[::-1], 3002) == expected
    for packet in stream[8:]:
        packet['arrival'] = None
    assert choose(samples(3.1), stream, 3002) == expected


@pytest.mark.parametrize('key,value', [('arrival',15001),('arrival',None),('stamp',0),
                                        ('arrival',-6000),('seq',8),('boundary',True)])
def test_invalid_delivery(key,value):
    stream = packets(PRESETS['late_P'])
    assert received(stream)['arrival'] == 15000
    stream[7][key] = value
    with pytest.raises(ValueError):
        choose(samples(3.1), stream, 0)


def test_duplicate_rejected():
    s = packets(PRESETS['loss_P'])
    with pytest.raises(ValueError):
        choose(samples(3.1), s+[s[7]], 0)


def test_only_final_ten_ms_used():
    assert decide(samples(3.30))[0] == 'base'
    h = samples(3.0)
    h[:300,13] = 100.
    assert decide(h)[0] == 'strong'
    h[300:,13] = 3.31
    assert decide(h)[0] == 'base'
    h[300:,13] = 3.29
    assert decide(h)[0] == 'strong'
    with pytest.raises(ValueError):
        decide(h[:-1])


@pytest.mark.parametrize('col,value', [(0,1.),(13,-1.),(13,np.inf),(3,np.nan)])
def test_bad_observation(col,value):
    h = samples(3.1)
    h[-1,col] = value
    with pytest.raises(ValueError):
        decide(h)


@pytest.mark.parametrize('cost,ok', [(5000000,True), (5000001,False)])
def test_selection_budget(monkeypatch, cost, ok):
    clock = iter([0, cost])
    monkeypatch.setattr(online,'perf_counter_ns',lambda:next(clock))
    recovery = Recovery()
    recovery.bank = {k:(v,k) for k,v in MOVES.items()}
    stream = packets(PRESETS['late_P'])
    if ok:
        cmd,method,event = recovery.pick(samples(3.1),stream,0)
        assert method == 'strong' and cmd == MOVES[method] and event['selection_us']==5000
    else:
        with pytest.raises(ValueError,match='deadline'):
            recovery.pick(samples(3.1),stream,0)


def test_no_early_mode_or_silent_redesign(tmp_path):
    assert not any(c['lag'] < 10 for c in RecoveryStation.presets.values())
    freeze(tmp_path)
    validate_design(tmp_path)
    with pytest.raises(FileExistsError):
        freeze(tmp_path)
    f = tmp_path/'design.json'
    f.write_text(f.read_text().replace('3.3,','3.5,'))
    with pytest.raises(ValueError):
        validate_design(tmp_path)


def test_closed_loop_wins_even_when_zero(monkeypatch, tmp_path):
    """Exercise actual poll ticks. Never let a timely zero invoke the fallback."""
    import live
    from types import SimpleNamespace
    model = SimpleNamespace(base=(np.zeros((16,17)),),cut=8,prepare=lambda *args:None)
    monkeypatch.setattr(live,'validate',lambda *args:tmp_path)
    monkeypatch.setattr(live,'arrays',lambda *args:(None,model.base[0]))
    monkeypatch.setattr(live,'read',lambda *args:{'phase_start':{'lower':400}})
    monkeypatch.setattr(live,'ProjectedPlan',lambda *args:model)
    monkeypatch.setattr(live,'planner',lambda *args:model.base)
    clock = iter([0,100000,5000000])
    monkeypatch.setattr(live,'perf_counter_ns',lambda:next(clock))
    history = samples(3.6)
    history[:,3] = np.arange(400)

    def primary(h, c, e):
        np.testing.assert_array_equal(h,history)
        return (0.,0.),{'zero':True}

    monkeypatch.setattr(live,'feedback',primary)

    class Checked(Exception):
        pass

    def inspect_callback(*args, **options):
        for i in range(1,12):
            block = history[(i-1)*50:i*50] if i <= 8 else np.full((50,14),999.)
            options['on_tick'](i,'transfer' if i<=8 else 'lower',block)
        assert options['lower_wait_ms'] == 15
        assert options['observation_age_ms'] == 20
        assert options['lower_controller'](None) == ((0.,0.),{'zero':True})
        assert options['lower_solver']((0.,0.),15) is model.base
        raise Checked

    monkeypatch.setattr(live,'simulate',inspect_callback)
    with pytest.raises(Checked):
        live.run(tmp_path,tmp_path,PRESETS['center_P'],{},
                 recovery=SimpleNamespace(prepare=lambda m:None))
