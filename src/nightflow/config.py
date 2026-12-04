"""Static configuration: district UTC offsets, planned operations and detector parameters."""

from __future__ import annotations

import csv
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

SECONDS_PER_DAY = 86_400
NIGHT_START_S = 2 * 3600  # 02:00 local
NIGHT_END_S = 4 * 3600  # 04:00 local (exclusive)
LATENESS_S = 6 * 3600  # allowed lateness after the window closes
READINGS_PER_NIGHT = 8  # 02:00, 02:15, ..., 03:45
MIN_READINGS = 6  # fewer present readings mark the night incomplete

_EPOCH_ORDINAL = date(1970, 1, 1).toordinal()


def date_to_night(d: date) -> int:
    """Night number: days since 1970-01-01 of the district's local calendar date."""
    return d.toordinal() - _EPOCH_ORDINAL


def night_to_date(night: int) -> date:
    return date.fromordinal(night + _EPOCH_ORDINAL)


def is_weekend(night: int) -> bool:
    """Saturday or Sunday on the local calendar (1970-01-01 was a Thursday)."""
    return (night + 3) % 7 >= 5


@dataclass(frozen=True)
class Params:
    """Detector and baseline parameters. `h` is the CUSUM decision threshold in sigma units.

    `weekend_uplift` is the fleet-wide day-type factor (weekend nights run 3% higher); night
    values are divided by it before they reach the baseline, so weekends do not look like leaks.
    """

    k: float = 0.5
    h: float = 4.074
    warmup_nights: int = 49
    window: int = 28
    guard: int = 21
    min_baseline: int = 14
    sigma_floor_frac: float = 0.02
    weekend_uplift: float = 0.03
    shewhart_arl0: float = 365.0
    auto_ack: bool = False

    def to_dict(self) -> dict[str, float | int | bool]:
        return asdict(self)


@dataclass(frozen=True)
class Config:
    """District offsets (minutes east of UTC) and the planned-operations calendar."""

    offsets_min: Mapping[str, int]
    ops: frozenset[tuple[str, int]] = field(default_factory=frozenset)


def write_ops_calendar(path: Path, rows: list[tuple[str, date, str]]) -> None:
    ordered = sorted(rows, key=lambda r: (r[0], r[1], r[2]))
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["dma", "date", "note"])
        for dma, day, note in ordered:
            writer.writerow([dma, day.isoformat(), note])


def read_ops_calendar(path: Path) -> frozenset[tuple[str, int]]:
    with path.open(newline="", encoding="utf-8") as fh:
        rows = csv.DictReader(fh)
        return frozenset(
            (row["dma"], date_to_night(date.fromisoformat(row["date"]))) for row in rows
        )
