"""Seeded generator for a fleet of district meters with injected leaks, outages and flushing.

Properties of the synthetic data (documented because tests and the README rely on them):

* 15-minute readings from 00:00 to 05:45 local time, 24 per night. The 02:00-04:00 window
  holds 8 of them.
* A district's night level is `base * (1 + 0.03 * weekend) * (1 + e_night)` with
  `e_night ~ N(0, cv)`, `cv` between 4% and 12%, and each reading carries independent 5%
  multiplicative noise. The standard deviation of a night mean in L/s is therefore
  `base * sqrt(cv^2 + 0.05^2 / 8)`; leak sizes are multiples of it.
* 1% of readings are sent twice with sequence numbers 1 and 2; in half of those the first
  delivery carries a wrong value and the resend the right one. 2% of first deliveries
  arrive up to 3 hours late.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

from .config import Config, date_to_night, night_to_date, write_ops_calendar
from .ingest import Reading

DEFAULT_START = date(2025, 1, 1)
READINGS_PER_DAY = 24
READ_CV = 0.05
WEEKEND_UPLIFT = 0.03
LEAK_NIGHTS = 90
LEAK_SIZES = (0.5, 1.0, 2.0, 3.0)
OUTAGE_NIGHTS = 5
FLUSH_SPIKE_SIGMA = 6.0
UTC_OFFSETS_MIN = (-360, -300, 0, 60, 120, 180, 330, 480)
MAX_DELAY_S = 3 * 3600


@dataclass(frozen=True)
class DmaSpec:
    name: str
    utc_offset_min: int
    base_flow: float
    cv: float

    @property
    def sigma_night(self) -> float:
        """Standard deviation of the 02:00-04:00 mean in L/s."""
        return self.base_flow * float(np.sqrt(self.cv**2 + READ_CV**2 / 8))


@dataclass(frozen=True)
class Leak:
    dma: str
    size_sigma: float
    start_night: int  # index from the first night of the fleet
    nights: int = LEAK_NIGHTS


@dataclass(frozen=True)
class Outage:
    dma: str
    start_night: int
    nights: int = OUTAGE_NIGHTS


@dataclass(frozen=True)
class Flush:
    dma: str
    nights: tuple[int, ...]
    spike_sigma: float


@dataclass
class Fleet:
    seed: int
    start_day: int
    n_nights: int
    specs: list[DmaSpec]
    leaks: list[Leak]
    outages: list[Outage]
    flushes: list[Flush]
    arrivals: list[Reading]
    truth_night_means: np.ndarray  # (dmas, nights); nan where the meter was out

    def spec(self, dma: str) -> DmaSpec:
        return next(s for s in self.specs if s.name == dma)

    def ops_rows(self) -> list[tuple[str, date, str]]:
        return [
            (f.dma, night_to_date(self.start_day + n), "planned mains flushing")
            for f in self.flushes
            for n in f.nights
        ]

    def config(self) -> Config:
        return Config(
            offsets_min={s.name: s.utc_offset_min for s in self.specs},
            ops=frozenset((d, date_to_night(day)) for d, day, _ in self.ops_rows()),
        )

    def night_date(self, index: int) -> date:
        return night_to_date(self.start_day + index)


def generate_fleet(
    seed: int = 21,
    n_dmas: int = 40,
    n_nights: int = 365,
    inject: bool = True,
    start: date = DEFAULT_START,
) -> Fleet:
    """Generate the fleet. With `inject=False` there are no leaks, outages or flushing."""
    rng = np.random.default_rng(seed)
    start_day = date_to_night(start)
    names = [f"DMA-{i + 1:02d}" for i in range(n_dmas)]
    base = np.exp(rng.uniform(np.log(2.0), np.log(40.0), n_dmas))
    cv = rng.uniform(0.04, 0.12, n_dmas)
    offsets = rng.choice(UTC_OFFSETS_MIN, n_dmas)
    specs = [
        DmaSpec(names[i], int(offsets[i]), round(float(base[i]), 3), round(float(cv[i]), 4))
        for i in range(n_dmas)
    ]
    base = np.array([s.base_flow for s in specs])
    cv = np.array([s.cv for s in specs])
    sigma_abs = np.array([s.sigma_night for s in specs])

    leaks: list[Leak] = []
    outages: list[Outage] = []
    flushes: list[Flush] = []
    if inject:
        order = [int(i) for i in rng.permutation(n_dmas)]
        sizes = list(LEAK_SIZES) * 3
        rng.shuffle(sizes)
        last_start = n_nights - LEAK_NIGHTS
        for i, size in zip(order[:12], sizes, strict=True):
            leaks.append(Leak(names[i], float(size), int(rng.integers(70, last_start))))
        for i in order[12:14]:
            outages.append(Outage(names[i], int(rng.integers(100, n_nights - 40))))
        first = int(rng.integers(100, n_nights - 40))
        flushes.append(Flush(names[order[14]], (first, first + 1), FLUSH_SPIKE_SIGMA))

    days = start_day + np.arange(n_nights)
    weekend = ((days + 3) % 7) >= 5  # 1970-01-01 was a Thursday
    e_night = rng.standard_normal((n_dmas, n_nights)) * cv[:, None]
    e_read = rng.standard_normal((n_dmas, n_nights, READINGS_PER_DAY)) * READ_CV
    level = base[:, None] * (1.0 + WEEKEND_UPLIFT * weekend[None, :]) * (1.0 + e_night)
    values = level[:, :, None] * (1.0 + e_read)

    add = np.zeros((n_dmas, n_nights))
    index = {n: i for i, n in enumerate(names)}
    for leak in leaks:
        i = index[leak.dma]
        add[i, leak.start_night : leak.start_night + leak.nights] += leak.size_sigma * sigma_abs[i]
    for fl in flushes:
        i = index[fl.dma]
        for n in fl.nights:
            add[i, n] += fl.spike_sigma * sigma_abs[i]
    values = np.round(values + add[:, :, None], 3)

    keep = np.ones(values.shape, dtype=bool)
    for out in outages:
        keep[index[out.dma], out.start_night : out.start_night + out.nights, :] = False

    slot = np.arange(READINGS_PER_DAY) * 900
    ts = days[None, :, None] * 86_400 + slot[None, None, :] - offsets[:, None, None] * 60
    dma_idx = np.broadcast_to(np.arange(n_dmas)[:, None, None], values.shape)

    truth = values[:, :, 8:16].mean(axis=2)
    for out in outages:
        truth[index[out.dma], out.start_night : out.start_night + out.nights] = np.nan

    f_ts = ts[keep]
    f_val = values[keep]
    f_dma = dma_idx[keep]
    n_rows = f_ts.size

    delayed = rng.random(n_rows) < 0.02
    arrival = f_ts + np.where(delayed, rng.integers(1, MAX_DELAY_S, n_rows), 0)
    seq = np.ones(n_rows, dtype=np.int64)
    sent = f_val.copy()

    resend = rng.random(n_rows) < 0.01
    corrected = resend & (rng.random(n_rows) < 0.5)
    wrong = f_val * (1.0 + rng.uniform(0.15, 0.4, n_rows) * rng.choice([-1.0, 1.0], n_rows))
    sent = np.where(corrected, np.round(wrong, 3), sent)
    r_ts, r_val, r_dma = f_ts[resend], f_val[resend], f_dma[resend]
    r_arrival = r_ts + rng.integers(900, MAX_DELAY_S, r_ts.size)

    all_ts = np.concatenate([f_ts, r_ts])
    all_dma = np.concatenate([f_dma, r_dma])
    all_seq = np.concatenate([seq, np.full(r_ts.size, 2, dtype=np.int64)])
    all_val = np.concatenate([sent, r_val])
    all_arr = np.concatenate([arrival, r_arrival])
    order_idx = np.lexsort((all_seq, all_ts, all_dma, all_arr))
    arrivals = [
        Reading(names[d], int(t), int(s), float(v))
        for d, t, s, v in zip(
            all_dma[order_idx].tolist(),
            all_ts[order_idx].tolist(),
            all_seq[order_idx].tolist(),
            all_val[order_idx].tolist(),
            strict=True,
        )
    ]
    return Fleet(seed, start_day, n_nights, specs, leaks, outages, flushes, arrivals, truth)


def perturb_arrivals(
    arrivals: list[Reading], seed: int, max_delay_s: int = MAX_DELAY_S, dup_frac: float = 0.01
) -> list[Reading]:
    """Re-deliver the same readings in a different order and add duplicate resends.

    Each reading's delivery time is moved later by up to `max_delay_s`; `dup_frac` of the
    readings are sent a second time with the same sequence number.
    """
    rng = np.random.default_rng(seed)
    n = len(arrivals)
    base_ts = np.array([r.ts for r in arrivals], dtype=np.int64)
    delay = rng.integers(0, max_delay_s + 1, n)
    dup = np.flatnonzero(rng.random(n) < dup_frac)
    dup_delay = rng.integers(0, max_delay_s + 1, dup.size)
    # New delivery time = event time + a fresh delay, so no reading is later than max_delay_s.
    times = np.concatenate([base_ts + delay, base_ts[dup] + dup_delay])
    idx = np.concatenate([np.arange(n), dup])
    order = np.lexsort((idx, times))
    return [arrivals[int(i)] for i in idx[order]]


def write_dataset(fleet: Fleet, out_dir: Path) -> list[Path]:
    """Write the small committed files: district config, planned operations, injected leaks."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dmas = out_dir / "dmas.csv"
    dmas.write_text(
        "dma,utc_offset_min,base_flow_lps,cv\n"
        + "".join(
            f"{s.name},{s.utc_offset_min},{s.base_flow},{s.cv}\n"
            for s in sorted(fleet.specs, key=lambda s: s.name)
        ),
        encoding="utf-8",
    )
    ops = out_dir / "ops_calendar.csv"
    write_ops_calendar(ops, fleet.ops_rows())
    leaks = out_dir / "injected_leaks.csv"
    leaks.write_text(
        "dma,size_sigma,start_date,nights\n"
        + "".join(
            f"{x.dma},{x.size_sigma},{fleet.night_date(x.start_night).isoformat()},{x.nights}\n"
            for x in sorted(fleet.leaks, key=lambda x: (x.start_night, x.dma))
        ),
        encoding="utf-8",
    )
    return [dmas, ops, leaks]
