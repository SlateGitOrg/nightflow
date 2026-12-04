from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from nightflow.config import is_weekend, read_ops_calendar
from nightflow.gen import generate_fleet, perturb_arrivals, write_dataset

DATA = Path(__file__).resolve().parent.parent / "data"


def test_fleet_has_the_documented_composition(fleet):
    assert len(fleet.specs) == 40 and fleet.n_nights == 365
    assert 340_000 < len(fleet.arrivals) < 365_000
    assert all(2 <= s.base_flow <= 40 and 0.04 <= s.cv <= 0.12 for s in fleet.specs)
    assert len(fleet.leaks) == 12 and len({x.dma for x in fleet.leaks}) == 12
    assert Counter(x.size_sigma for x in fleet.leaks) == {0.5: 3, 1.0: 3, 2.0: 3, 3.0: 3}
    assert all(61 <= x.start_night and x.start_night + x.nights <= 365 for x in fleet.leaks)
    assert len(fleet.outages) == 2 and all(o.nights == 5 for o in fleet.outages)
    assert len(fleet.flushes) == 1 and len(fleet.flushes[0].nights) == 2
    injected = [x.dma for x in fleet.leaks] + [o.dma for o in fleet.outages]
    assert not {fleet.flushes[0].dma} & set(injected)
    assert len(set(injected)) == 14


def test_generation_is_deterministic_and_seed_dependent():
    a = generate_fleet(7, n_dmas=16, n_nights=250)
    b = generate_fleet(7, n_dmas=16, n_nights=250)
    c = generate_fleet(8, n_dmas=16, n_nights=250)
    assert a.arrivals == b.arrivals
    assert a.arrivals != c.arrivals


def test_resends_and_delays_are_present(fleet):
    seqs = Counter(r.seq for r in fleet.arrivals)
    assert 0.008 < seqs[2] / len(fleet.arrivals) < 0.012
    # Arrival order differs from event order for a visible share of readings.
    ts = np.array([r.ts for r in fleet.arrivals])
    assert (np.diff(ts) < 0).mean() > 0.01


def test_outage_nights_have_no_readings_and_truth_is_nan(fleet):
    out = fleet.outages[0]
    offset = fleet.spec(out.dma).utc_offset_min * 60
    first = (fleet.start_day + out.start_night) * 86_400 - offset
    last = first + out.nights * 86_400
    got = [r for r in fleet.arrivals if r.dma == out.dma and first <= r.ts < last]
    assert got == []
    assert np.isnan(
        fleet.truth_night_means[fleet.specs.index(fleet.spec(out.dma))][
            out.start_night : out.start_night + out.nights
        ]
    ).all()


def test_weekend_helper_matches_the_calendar():
    # 2025-01-04 is a Saturday, 2025-01-06 a Monday.
    from datetime import date

    from nightflow.config import date_to_night

    assert is_weekend(date_to_night(date(2025, 1, 4)))
    assert is_weekend(date_to_night(date(2025, 1, 5)))
    assert not is_weekend(date_to_night(date(2025, 1, 6)))


def test_committed_data_files_match_the_generator(fleet, tmp_path):
    written = write_dataset(fleet, tmp_path)
    for path in written:
        assert path.read_text() == (DATA / path.name).read_text()
    assert read_ops_calendar(DATA / "ops_calendar.csv") == fleet.config().ops


def test_perturbed_arrivals_keep_every_reading_and_add_only_duplicates(fleet):
    sample = fleet.arrivals[:20_000]
    out = perturb_arrivals(sample, seed=4, dup_frac=0.01)
    assert set(out) == set(sample)
    assert len(out) > len(sample)
    assert out != sample
