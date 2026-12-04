from __future__ import annotations

import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from nightflow.config import LATENESS_S, NIGHT_END_S
from nightflow.ingest import Ingestor, Reading, close_time, locate

DAY = 20_000  # an arbitrary local calendar day number
HOUR = 3600


def night_readings(dma: str, day: int, values: list[float], offset_min: int = 0, seq: int = 1):
    start = day * 86_400 + 2 * HOUR - offset_min * 60
    return [Reading(dma, start + 900 * i, seq, v) for i, v in enumerate(values)]


def close_with_next_day(ing: Ingestor, dma: str, day: int, offset_min: int = 0):
    """Advance the watermark past the lateness bound with a reading on the next day."""
    ts = (day + 1) * 86_400 - offset_min * 60
    return ing.feed(Reading(dma, ts, 1, 0.0))


def test_eight_readings_give_the_mean_and_a_complete_night():
    ing = Ingestor({"A": 0})
    values = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0]
    for r in night_readings("A", DAY, values):
        assert ing.feed(r) == []
    (night,) = close_with_next_day(ing, "A", DAY)
    assert night.night == DAY
    assert night.n_readings == 8
    assert night.complete
    assert night.value == pytest.approx(13.5)


def test_five_of_eight_readings_is_incomplete_and_six_is_complete():
    ing = Ingestor({"A": 0})
    for r in night_readings("A", DAY, [10, 11, 12, 13, 14, 15, 16, 17])[:5]:
        ing.feed(r)
    (five,) = close_with_next_day(ing, "A", DAY)
    assert (five.n_readings, five.complete) == (5, False)
    assert five.value == pytest.approx(12.0)

    for r in night_readings("A", DAY + 1, [10, 11, 12, 13, 14, 15, 16, 17])[:6]:
        ing.feed(r)
    (six,) = close_with_next_day(ing, "A", DAY + 1)
    assert (six.n_readings, six.complete) == (6, True)


def test_resend_with_higher_sequence_replaces_the_value():
    ing = Ingestor({"A": 0})
    rs = night_readings("A", DAY, [10, 11, 12, 13, 14, 15, 16, 17])
    for r in rs:
        ing.feed(r)
    # The 03:00 reading (index 4, value 14) is corrected to 22: the mean moves by 8 / 8.
    ing.feed(Reading("A", rs[4].ts, 2, 22.0))
    (night,) = close_with_next_day(ing, "A", DAY)
    assert night.value == pytest.approx(14.5)


def test_resend_that_arrives_before_the_original_still_wins():
    ing = Ingestor({"A": 0})
    rs = night_readings("A", DAY, [10, 11, 12, 13, 14, 15, 16, 17])
    ing.feed(Reading("A", rs[0].ts, 2, 20.0))
    for r in rs:
        ing.feed(r)  # includes the stale seq 1 for index 0
    (night,) = close_with_next_day(ing, "A", DAY)
    assert night.value == pytest.approx((20 + 11 + 12 + 13 + 14 + 15 + 16 + 17) / 8)
    assert ing.superseded == 1


def test_duplicate_with_same_sequence_is_a_no_op():
    ing = Ingestor({"A": 0})
    rs = night_readings("A", DAY, [10, 11, 12, 13, 14, 15, 16, 17])
    for r in rs + rs:
        ing.feed(r)
    (night,) = close_with_next_day(ing, "A", DAY)
    assert night.n_readings == 8
    assert night.value == pytest.approx(13.5)


def test_window_is_in_the_districts_fixed_utc_offset():
    # +05:30: local 02:00 is 20:30 UTC on the previous calendar day.
    ing = Ingestor({"A": 330})
    rs = night_readings("A", DAY, [10, 11, 12, 13, 14, 15, 16, 17], offset_min=330)
    assert locate(rs[0].ts, 330 * 60) == (DAY, 2 * HOUR)
    assert rs[0].ts % 86_400 == 20 * HOUR + 30 * 60
    for r in rs:
        ing.feed(r)
    (night,) = close_with_next_day(ing, "A", DAY, offset_min=330)
    assert (night.night, night.n_readings) == (DAY, 8)


def test_readings_outside_the_window_do_not_count():
    ing = Ingestor({"A": 0})
    base = DAY * 86_400
    for ts in (base + 1 * HOUR + 45 * 60, base + 4 * HOUR, base + 5 * HOUR):
        ing.feed(Reading("A", ts, 1, 99.0))
    assert ing.outside_window == 3
    assert ing.flush() == []


def test_night_closes_only_when_the_watermark_passes_window_end_plus_lateness():
    ing = Ingestor({"A": 0})
    for r in night_readings("A", DAY, [10, 11, 12, 13, 14, 15, 16, 17]):
        ing.feed(r)
    edge = close_time(DAY, 0)
    assert edge == DAY * 86_400 + NIGHT_END_S + LATENESS_S
    assert ing.feed(Reading("A", edge, 1, 0.0)) == []  # equal is not "passes"
    assert len(ing.feed(Reading("A", edge + 1, 1, 0.0))) == 1


def test_reading_for_a_closed_night_is_dropped_and_counted():
    ing = Ingestor({"A": 0})
    rs = night_readings("A", DAY, [10, 11, 12, 13, 14, 15, 16, 17])
    for r in rs[:7]:
        ing.feed(r)
    (night,) = close_with_next_day(ing, "A", DAY)
    assert night.n_readings == 7
    assert ing.feed(rs[7]) == []
    assert ing.late_dropped == 1


def test_late_but_within_the_bound_is_included():
    ing = Ingestor({"A": 0})
    rs = night_readings("A", DAY, [10, 11, 12, 13, 14, 15, 16, 17])
    for r in rs[:7]:
        ing.feed(r)
    ing.feed(Reading("A", DAY * 86_400 + 9 * HOUR, 1, 0.0))  # watermark 09:00, before 10:00
    ing.feed(rs[7])
    (night,) = close_with_next_day(ing, "A", DAY)
    assert night.n_readings == 8


def test_nights_without_any_reading_are_emitted_as_empty_incomplete_nights():
    ing = Ingestor({"A": 0})
    readings = [
        r for d in (DAY, DAY + 3) for r in night_readings("A", d, [10, 11, 12, 13, 14, 15, 16, 17])
    ]
    out = ing.feed_all(readings)
    assert [n.night for n in out] == [DAY, DAY + 1, DAY + 2, DAY + 3]
    assert [n.complete for n in out] == [True, False, False, True]
    assert math.isnan(out[1].value) and out[1].n_readings == 0


def test_unknown_district_is_rejected():
    with pytest.raises(ValueError, match="unknown district"):
        Ingestor({"A": 0}).feed(Reading("B", 0, 1, 1.0))


@settings(deadline=None, max_examples=60)
@given(
    values=st.lists(st.floats(1, 50, allow_nan=False), min_size=8, max_size=8),
    perm=st.permutations(range(8)),
    dup=st.lists(st.integers(0, 7), max_size=6),
)
def test_night_value_does_not_depend_on_arrival_order_or_duplicates(values, perm, dup):
    rs = night_readings("A", DAY, values)
    ordered = Ingestor({"A": 0})
    for r in rs:
        ordered.feed(r)
    shuffled = Ingestor({"A": 0})
    for i in [*perm, *dup]:
        shuffled.feed(rs[i])
    for r in rs:  # a duplicate may have come first; the full set still lands
        shuffled.feed(r)
    assert ordered.flush()[0].value == shuffled.flush()[0].value
