"""Small synthetic scenarios for the pipeline logic."""

from __future__ import annotations

import numpy as np

from nightflow.config import Config, Params
from nightflow.ingest import Reading
from nightflow.pipeline import Pipeline

DAY0 = 20_000  # a Wednesday; weekends are handled by weekend_uplift=0 below


def night_stream(values, start=DAY0, skip=()):
    """One reading per slot, all equal to the night's value."""
    out = []
    for i, v in enumerate(values):
        if start + i in skip:
            continue
        base = (start + i) * 86_400 + 7200
        out += [Reading("A", base + 900 * j, 1, float(v)) for j in range(8)]
        out.append(Reading("A", (start + i) * 86_400 + 5 * 3600, 1, float(v)))
    return out


def make_pipeline(**kw):
    return Pipeline(Config({"A": 0}), Params(h=4.0, weekend_uplift=0.0, **kw))


def noisy(n, seed=0, level=20.0, sd=0.5):
    return level + np.random.default_rng(seed).standard_normal(n) * sd


def test_step_change_is_alarmed_and_located():
    base = noisy(120)
    values = np.concatenate([base[:80], base[80:] + 3.0])  # +6 sigma from night 80
    pipe = make_pipeline()
    pipe.run(night_stream(values))
    assert len(pipe.alarms) == 1
    a = pipe.alarms[0]
    assert a.night - DAY0 in {80, 81}
    assert abs(a.change_night - DAY0 - 80) <= 1
    assert a.shift_sigma > 3


def test_baseline_refuses_nights_with_a_high_statistic():
    values = np.concatenate([noisy(80), noisy(40, 1) + 3.0])
    pipe = make_pipeline()
    pipe.run(night_stream(values))
    learned = set(pipe.states["A"].baseline.values)
    # Once S passes h/2 the shifted nights are not learned; only the first ones can be.
    leak_nights = [DAY0 + n for n in range(80, 120)]
    assert sum(n in learned for n in leak_nights) <= 1


def test_a_slow_leak_is_alarmed_before_the_baseline_can_follow_it():
    """A 0.7 sigma step is caught within 70 nights; the baseline window ends 21 nights back."""
    values = np.concatenate([noisy(90, 3), noisy(150, 4) + 0.35])  # 0.7 sigma step
    guarded = make_pipeline(auto_ack=True)
    guarded.run(night_stream(values))
    assert any(a.night - DAY0 < 160 for a in guarded.alarms)


def test_incomplete_night_holds_s_and_stays_out_of_the_baseline():
    values = noisy(100)
    pipe = make_pipeline()
    stream = night_stream(values, skip={DAY0 + 70})
    pipe.run(stream)
    rec = {r.night: r for r in pipe.records}
    assert rec[DAY0 + 70].status == "held-incomplete"
    assert rec[DAY0 + 70].s == rec[DAY0 + 69].s
    assert DAY0 + 70 not in pipe.states["A"].baseline.values


def test_too_little_history_learns_instead_of_scoring():
    pipe = Pipeline(Config({"A": 0}), Params(h=4.0, weekend_uplift=0.0, warmup_nights=2))
    pipe.run(night_stream(noisy(70)))
    statuses = [r.status for r in pipe.records]
    assert statuses[:2] == ["warmup", "warmup"]
    assert set(statuses[2:20]) == {"no-baseline"}
    assert statuses[-1] == "scored"
