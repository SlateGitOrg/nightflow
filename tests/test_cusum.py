from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from nightflow.baseline import Baseline
from nightflow.cusum import Cusum, cusum_path
from nightflow.shewhart import shewhart_alarm, shewhart_c


def test_cusum_fixture_matches_the_hand_computation():
    z = [0, 0, 2, 2, 2, -3]
    s, alarm, change = cusum_path(z, k=0.5, h=3.0)
    assert s.tolist() == [0.0, 0.0, 1.5, 3.0, 4.5, 1.0]
    assert alarm == 4  # S = 3.0 at index 3 is not strictly greater than h
    assert change == 2


def test_stateful_cusum_agrees_with_the_fixture_and_estimates_the_shift():
    c = Cusum(0.5, 3.0)
    raised = [c.update(night, x) for night, x in enumerate([0, 0, 2, 2, 2, -3])]
    assert raised == [False, False, False, False, True, False]
    assert c.s == pytest.approx(1.0)
    c2 = Cusum(0.5, 3.0)
    for night, x in enumerate([0, 0, 2, 2, 2]):
        c2.update(night, x)
    assert c2.change_night == 2
    assert c2.n_since_change == 3
    assert c2.shift_estimate() == pytest.approx(2.0)  # k + S / n = 0.5 + 4.5 / 3


def test_only_one_alarm_is_open_until_acknowledged():
    c = Cusum(0.5, 3.0)
    raised = [c.update(n, 2.0) for n in range(8)]
    assert raised.count(True) == 1
    c.acknowledge()
    assert (c.s, c.change_night, c.open) == (0.0, None, False)
    assert c.update(9, 2.0) is False  # S = 1.5
    assert c.update(10, 2.0) is False  # S = 3.0, not above h
    assert c.update(11, 2.0) is True


def test_cusum_state_round_trips():
    c = Cusum(0.5, 3.0)
    for n, x in enumerate([1.0, 2.0, 2.5]):
        c.update(n, x)
    d = Cusum(0.5, 3.0)
    d.load(c.to_dict())
    assert d.to_dict() == c.to_dict()


@settings(deadline=None, max_examples=80)
@given(st.lists(st.floats(-6, 6, allow_nan=False), min_size=1, max_size=200))
def test_stateful_cusum_matches_reference_path_and_stays_non_negative(z):
    s_ref, _, _ = cusum_path(z, 0.5, 1e9)
    c = Cusum(0.5, 1e9)
    got = []
    for n, x in enumerate(z):
        c.update(n, x)
        got.append(c.s)
    assert np.allclose(got, s_ref)
    assert min(got) >= 0.0


def test_shewhart_threshold_for_one_false_alarm_a_year():
    assert shewhart_c(365) == pytest.approx(2.777, abs=5e-4)
    assert round(shewhart_c(365), 3) == 2.777
    assert shewhart_alarm(2.8, 2.777) and not shewhart_alarm(2.777, 2.777)


def test_baseline_window_ends_after_a_guard_gap_and_ignores_newer_nights():
    b = Baseline(window=28, guard=21, min_nights=14)
    t = 100
    for n in range(t - 48, t - 20):  # t-48 .. t-21 inclusive: 28 nights
        b.accept(n, 10.0 + (n % 2))
    for n in range(t - 20, t):  # the guard gap: a developing leak sits here
        b.accept(n, 500.0)
    b.accept(t - 49, 900.0)  # just outside the old edge
    med, sigma = b.estimate(t)
    assert med == pytest.approx(10.5)  # 14 nights at 10, 14 at 11
    assert sigma == pytest.approx(0.5 * 1.4826)


def test_baseline_sigma_floor_and_minimum_history():
    b = Baseline(min_nights=14, sigma_floor_frac=0.02)
    for n in range(0, 10):
        b.accept(n, 50.0)
    assert b.estimate(60) is None  # 10 accepted nights is below the minimum
    for n in range(10, 28):
        b.accept(n, 50.0)
    med, sigma = b.estimate(60)
    assert (med, sigma) == (50.0, pytest.approx(1.0))  # MAD is 0, floor is 2% of 50


def test_baseline_prune_and_round_trip():
    b = Baseline()
    for n in range(200):
        b.accept(n, float(n))
    b.prune(150)
    assert min(b.values) == 150 - 21 - 28 + 1
    b.estimate(160)
    again = Baseline.from_dict(b.to_dict())
    assert again.values == b.values
    assert again.last == b.last is not None


def test_baseline_keeps_the_last_good_estimate_when_the_window_starves():
    b = Baseline(min_nights=14)
    for n in range(0, 28):
        b.accept(n, 10.0 + (n % 3))
    good = b.estimate(60)
    assert good is not None
    # By night 120 the window [72, 99] holds nothing: the old estimate is kept.
    assert b.estimate(120) == good
    assert Baseline(min_nights=14).estimate(120) is None
