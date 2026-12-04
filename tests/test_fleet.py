"""End-to-end checks on the seeded fleet (seed 21)."""

from __future__ import annotations

import json
import math
from dataclasses import replace

import numpy as np
import pytest

from nightflow import checkpoint
from nightflow.config import Config, Params
from nightflow.evaluate import (
    alarms_in_leak_windows,
    calibrate_on_twin,
    clopper_pearson,
    evaluate_fleet,
    leak_window,
    run_fleet,
)
from nightflow.gen import perturb_arrivals
from nightflow.pipeline import Pipeline


def test_closed_nights_equal_the_generator_truth(fleet, pipe):
    """Resends, duplicates and late deliveries leave exactly the true night means."""
    index = {s.name: i for i, s in enumerate(fleet.specs)}
    checked = 0
    for r in pipe.records:
        truth = fleet.truth_night_means[index[r.dma], r.night - fleet.start_day]
        if math.isnan(truth):
            assert math.isnan(r.value)
        else:
            assert r.value == pytest.approx(truth, abs=1e-9)
            checked += 1
    assert checked > 14_000
    assert pipe.ingest.late_dropped == 0
    assert (
        pipe.ingest.replaced + pipe.ingest.superseded > 1_000
    )  # the resends inside the night windows


def test_every_two_and_three_sigma_leak_is_detected_within_seven_nights(evaluation):
    strong = [o for o in evaluation.outcomes if o.leak.size_sigma >= 2.0]
    assert len(strong) == 6
    assert all(o.cusum_detected and o.cusum_delay <= 7 for o in strong)


def test_cusum_total_delay_beats_shewhart_at_the_same_false_alarm_rate(evaluation):
    assert len(evaluation.outcomes) == 12
    fa = evaluation.false_alarms
    # The Shewhart threshold is matched on the twin: its false alarms sit with the CUSUM's.
    assert evaluation.c > evaluation.c_nominal + 0.5
    assert fa.expected / 2 <= fa.shewhart <= fa.expected * 2
    assert evaluation.cusum_total < evaluation.shewhart_total
    assert all(o.cusum_detected for o in evaluation.outcomes)
    # Leaks stay open once confirmed, so the baseline is not reset to absorb them: DMA-03
    # (2 sigma) is seen by the CUSUM and by Shewhart at the N(0, 1) threshold alike.
    nominal_missed = [o.leak.dma for o in evaluation.outcomes if not o.nominal_detected]
    assert "DMA-03" not in nominal_missed
    assert sum(not o.shewhart_detected for o in evaluation.outcomes) >= 4


def test_the_unmatched_shewhart_threshold_is_quicker_but_raises_four_times_the_alarms(evaluation):
    """c = 2.777 comes from N(0, 1); on these residuals it buys speed with false alarms."""
    fa = evaluation.false_alarms
    assert fa.nominal > 3 * fa.cusum
    both = [o for o in evaluation.outcomes if o.cusum_detected and o.nominal_detected]
    faster = sum(o.nominal_delay < o.cusum_delay for o in both)
    assert faster > len(both) / 2


def test_acknowledging_a_true_alarm_lets_the_baseline_absorb_the_leak(fleet, pipe, evaluation):
    """`pipe` acknowledges every alarm, which resets S, so the nights of a leak pass the
    S < h/2 gate and the baseline learns the leak after the guard gap. Shewhart shares that
    baseline and never sees the 2-sigma leak; the evaluation's open alarm keeps it visible."""
    leak = next(x for x in fleet.leaks if x.dma == "DMA-03")
    window = leak_window(fleet, leak)
    absorbed = [r for r in pipe.records if r.dma == "DMA-03" and r.night in window]
    assert len(absorbed) == 90
    assert not any(r.z > evaluation.c_nominal for r in absorbed)
    kept = next(o for o in evaluation.outcomes if o.leak.dma == "DMA-03")
    assert kept.nominal_detected and kept.cusum_detected


def test_calibrated_h_is_well_above_the_gaussian_h(calibration):
    """Baseline error widens and correlates the residuals, so the bootstrap h is larger."""
    assert calibration.h_siegmund == pytest.approx(4.074, abs=0.01)
    assert calibration.h > calibration.h_siegmund + 1.5
    assert len(calibration.passes) == 3


def test_false_alarms_are_within_a_factor_of_two_of_the_design(evaluation):
    fa = evaluation.false_alarms
    assert fa.nights > 9_000
    assert fa.expected / 2 <= fa.cusum <= fa.expected * 2
    assert fa.ci_low < 1 / 365 < fa.ci_high
    assert fa.confidence == 0.99
    # c = 2.777 comes from N(0, 1); real residuals have heavier tails, so it runs above design.
    assert fa.nominal > fa.cusum


def test_an_iid_bootstrap_threshold_gives_far_more_false_alarms_than_designed(fleet, evaluation):
    """Residuals share the baseline's error from night to night; ignoring that is not safe."""
    iid = calibrate_on_twin(21, block=1)
    assert iid.h < evaluation.params.h
    ev = evaluate_fleet(fleet, Params(h=iid.h), iid)
    assert ev.false_alarms.cusum > 1.5 * ev.false_alarms.expected


def test_clopper_pearson_known_values():
    lo, hi = clopper_pearson(0, 100, 0.95)
    assert lo == 0.0 and hi == pytest.approx(0.0362, abs=1e-4)
    lo, hi = clopper_pearson(10, 100, 0.95)
    assert (lo, hi) == (pytest.approx(0.0490, abs=1e-4), pytest.approx(0.1762, abs=1e-4))


def test_held_nights_leave_s_unchanged_and_raise_no_alarm(fleet, pipe):
    by_dma: dict[str, list] = {}
    for r in pipe.records:
        by_dma.setdefault(r.dma, []).append(r)
    ops = fleet.config().ops
    held = 0
    for out in fleet.outages:
        rows = by_dma[out.dma]
        nights = [
            r
            for r in rows
            if out.start_night <= r.night - fleet.start_day < out.start_night + out.nights
        ]
        assert len(nights) == 5
        assert all(r.status == "held-incomplete" and not r.cusum_alarm for r in nights)
        before = next(r for r in rows if r.night == nights[0].night - 1)
        assert all(r.s == before.s for r in nights)
        held += len(nights)
    flush = fleet.flushes[0]
    rows = by_dma[flush.dma]
    for n in flush.nights:
        r = next(r for r in rows if r.night == fleet.start_day + n)
        prev = next(p for p in rows if p.night == r.night - 1)
        assert (flush.dma, r.night) in ops
        assert r.status == "held-ops" and r.s == prev.s and not r.cusum_alarm
        held += 1
    assert held == 12


def test_the_flush_nights_would_alarm_without_the_calendar(fleet, params):
    no_ops = Config(fleet.config().offsets_min)
    flush = fleet.flushes[0]
    arrivals = [r for r in fleet.arrivals if r.dma == flush.dma]
    pipe = Pipeline(no_ops, params)
    pipe.run(arrivals)
    nights = {fleet.start_day + n for n in flush.nights}
    assert any(a.night in nights for a in pipe.alarms)


def _cut_pipeline(fleet, params):
    cut_ts = (fleet.start_day + 181) * 86_400
    cut = next(i for i, r in enumerate(fleet.arrivals) if r.ts >= cut_ts)
    first = Pipeline(fleet.config(), params)
    for r in fleet.arrivals[:cut]:
        first.feed(r)
    snap = checkpoint.loads(checkpoint.dumps(first.snapshot()))
    return cut, snap


def test_checkpoint_after_night_180_continues_from_the_cut_to_the_same_alarm_list(
    fleet, params, pipe
):
    """Only the readings after the cut are fed: the snapshot carries each district's open
    night buffers and watermark, so the night in progress is not lost."""
    cut, snap = _cut_pipeline(fleet, params)
    assert max(d["last_closed"] for d in snap["dmas"].values()) >= fleet.start_day + 180
    assert len({d["last_closed"] for d in snap["dmas"].values()}) > 1  # per-district progress
    assert sum(len(d["open"]) for d in snap["ingest"].values()) > 0  # nights in flight

    second = Pipeline.restore(fleet.config(), params, snap)
    for r in fleet.arrivals[cut:]:
        second.feed(r)
    second.flush()
    assert second.alarms == pipe.alarms
    assert len(pipe.alarms) > 30
    # Every night closed after the cut matches the uninterrupted run, value for value.
    tail = {(r.dma, r.night): r for r in pipe.records}
    assert second.records
    for r in second.records:
        ref = tail[(r.dma, r.night)]
        assert r.status == ref.status and r.cusum_alarm == ref.cusum_alarm
        assert r.s == ref.s
        assert r.value == ref.value or (r.value != r.value and ref.value != ref.value)


def test_checkpoint_also_restores_by_replaying_the_whole_log(fleet, params, pipe):
    _, snap = _cut_pipeline(fleet, params)
    second = Pipeline.restore(fleet.config(), params, snap)
    for r in fleet.arrivals:  # closed nights are skipped, open nights are idempotent upserts
        second.feed(r)
    second.flush()
    assert second.ingest.late_dropped > 0
    assert second.alarms == pipe.alarms


def test_checkpoint_json_is_plain_and_rejects_other_parameters(fleet, params):
    p = Pipeline(fleet.config(), params)
    for r in fleet.arrivals[:30_000]:
        p.feed(r)
    snap = json.loads(checkpoint.dumps(p.snapshot()))
    assert set(snap) == {"version", "params", "dmas", "ingest", "alarms"}
    some = next(iter(snap["dmas"].values()))
    assert set(some) == {"first_night", "last_closed", "baseline", "cusum", "open_alarm"}
    assert set(some["baseline"]) == {"values", "last"}
    with pytest.raises(ValueError, match="different parameters"):
        Pipeline.restore(fleet.config(), replace(params, h=params.h + 1), snap)
    with pytest.raises(ValueError, match="version"):
        checkpoint.loads(json.dumps({"version": 99}))


def test_shuffled_deliveries_with_duplicates_give_identical_alarms(fleet, params, pipe):
    shuffled = perturb_arrivals(fleet.arrivals, seed=9, dup_frac=0.01)
    assert len(shuffled) > len(fleet.arrivals) * 1.009
    again = run_fleet(fleet, replace(params))
    other = Pipeline(fleet.config(), params)
    other.run(shuffled)
    assert other.ingest.late_dropped == 0
    assert pipe.alarms == again.alarms

    def ordered(alarms):  # districts close their nights at different times in a new order
        return sorted(alarms, key=lambda a: (a.night, a.dma))

    assert ordered(other.alarms) == ordered(pipe.alarms)
    assert len(pipe.alarms) > 30

    def table(p):
        return {
            (r.dma, r.night): tuple(None if x != x else x for x in (r.value, r.z, r.s))
            + (r.status, r.cusum_alarm, r.shewhart_alarm)
            for r in p.records
        }

    assert table(other) == table(pipe)


def test_unacknowledged_alarms_stay_open_one_per_district(fleet, params):
    pipe = run_fleet(fleet, replace(params, auto_ack=False))
    names = [a.dma for a in pipe.alarms]
    assert len(names) == len(set(names))
    # One open alarm per district means an earlier false alarm shadows a later leak, so each
    # leak is checked for an alarm inside its own 90-night window, not for any alarm.
    found = alarms_in_leak_windows(fleet, pipe.alarms)
    missed = [leak.dma for leak, alarm in found if alarm is None]
    assert missed == ["DMA-26"]
    shadow = next(a for a in pipe.alarms if a.dma == "DMA-26")
    leak26 = next(x for x in fleet.leaks if x.dma == "DMA-26")
    assert shadow.night < fleet.start_day + leak26.start_night  # a false alarm came first
    # Acknowledging one frees that district to alarm again.
    assert pipe.states[names[0]].open_alarm is not None
    pipe.acknowledge(names[0])
    assert pipe.states[names[0]].open_alarm is None


def test_every_leak_alarms_inside_its_window_when_false_alarms_are_acknowledged(
    fleet, pipe, evaluation
):
    for leak, alarm in alarms_in_leak_windows(fleet, pipe.alarms):
        assert alarm is not None, leak.dma
        assert alarm.night in leak_window(fleet, leak)
        assert alarm.night - (fleet.start_day + leak.start_night) + 1 <= 30
    assert all(o.cusum_detected for o in evaluation.outcomes)


def test_alarm_estimates_for_a_strong_leak(fleet, pipe):
    leaks = {x.dma: x for x in fleet.leaks if x.size_sigma == 3.0}
    seen = 0
    for a in pipe.alarms:
        leak = leaks.get(a.dma)
        if leak is None:
            continue
        start = fleet.start_day + leak.start_night
        if start <= a.night < start + 90:
            assert abs(a.change_night - start) <= 2
            assert 1.5 < a.shift_sigma < 4.5
            # The injected leak adds size_sigma x the district's night sigma (L/s); the estimate
            # uses the baseline's sigma and an early-alarm S, so it is held to within 50%.
            true_flow = leak.size_sigma * fleet.spec(a.dma).sigma_night
            assert a.shift_flow == pytest.approx(true_flow, rel=0.5)
            seen += 1
            leaks.pop(a.dma)
    assert seen == 3


def test_no_alarm_during_warm_up(fleet, pipe):
    first = {}
    for r in pipe.records:
        first.setdefault(r.dma, r.night)
    for a in pipe.alarms:
        assert a.night - first[a.dma] >= 49
    assert all(
        r.status in {"warmup", "held-ops", "held-incomplete"}
        for r in pipe.records
        if r.night - first[r.dma] < 49
    )


def test_z_scores_in_control_have_near_zero_mean(fleet, pipe):
    leak_dmas = {x.dma for x in fleet.leaks}
    z = np.array([r.z for r in pipe.records if r.status == "scored" and r.dma not in leak_dmas])
    assert abs(z.mean()) < 0.1
    assert 0.9 < z.std() < 1.4
