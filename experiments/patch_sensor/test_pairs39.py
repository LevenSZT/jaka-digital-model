import pytest

from check_pairs39 import difference, verify_trial


def test_discordant_and_censored():
    stop = dict(passed=False)
    ok = dict(passed=True, green_mm=1, orange_mm=2, green_deg=-4, orange_deg=3)
    latest = {1:stop, 2:ok, 3:stop, 4:ok}
    median = {1:ok, 2:stop, 3:stop, 4:dict(ok, green_deg=-1)}
    result = difference(latest, median)
    assert result['median_only'] == [1]
    assert result['latest_only'] == [2]
    assert result['neither'] == [3]
    assert result['both'] == 1 and result['exact_p'] == 1
    assert result['deg'] == dict(latest=4, median=3, median_better=1)
    assert difference({1:stop}, {1:stop})['both'] == 0
    with pytest.raises(ValueError):
        difference(latest, {1:ok})


def test_exact_p():
    first = {i:dict(passed=False) for i in range(6)}
    second = {i:dict(passed=True) for i in first}
    assert difference(first, second)['exact_p'] == pytest.approx(2/64)


def test_trace_requires_all_checks_or_reason():
    t = dict(case={}, profile='stress', filtering='latest', mode='fast', passed=False)
    with pytest.raises(ValueError):
        verify_trial(t, {}, 'stress', 'latest')
    verify_trial(dict(t, rejected=dict(reason='contact')), {}, 'stress', 'latest')
    with pytest.raises(ValueError):
        verify_trial(dict(t, result=dict(checks={'1_lift':True}), passed=True),
                     {}, 'stress', 'latest')
    with pytest.raises(ValueError):
        verify_trial(dict(t, rejected=dict(reason='contact')), {}, 'mixed', 'latest')
