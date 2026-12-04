"""Streaming ingest: idempotent upsert, per-district night windows and watermark closing."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, NamedTuple

from .config import (
    LATENESS_S,
    MIN_READINGS,
    NIGHT_END_S,
    NIGHT_START_S,
    SECONDS_PER_DAY,
)


class Reading(NamedTuple):
    dma: str
    ts: int  # UTC epoch seconds, event time
    seq: int  # sequence number; the highest one for a (dma, ts) wins
    value: float  # flow in L/s


@dataclass(frozen=True)
class NightValue:
    dma: str
    night: int
    value: float  # mean of the readings present; nan when none arrived
    n_readings: int
    complete: bool


@dataclass
class _Dma:
    offset_s: int
    watermark: int | None = None
    last_closed: int | None = None
    open: dict[int, dict[int, tuple[int, float]]] = field(default_factory=dict)


def locate(ts: int, offset_s: int) -> tuple[int, int]:
    """Local calendar day number and second of day for a UTC timestamp and a fixed offset."""
    return divmod(ts + offset_s, SECONDS_PER_DAY)


def close_time(night: int, offset_s: int) -> int:
    """UTC time after which the watermark closes the night: 04:00 local plus the lateness."""
    return night * SECONDS_PER_DAY + NIGHT_END_S + LATENESS_S - offset_s


class Ingestor:
    """Turns an unordered stream of readings into closed night values.

    A night closes when its district's watermark (the largest event time seen for that
    district) passes 04:00 local plus six hours. Readings for a closed night are counted
    and dropped. Nights with no readings at all are emitted as empty incomplete nights when
    a later night closes, so downstream sees consecutive nights.
    """

    def __init__(self, offsets_min: Mapping[str, int]) -> None:
        self._dmas = {name: _Dma(offset_s=off * 60) for name, off in offsets_min.items()}
        self.late_dropped = 0
        self.outside_window = 0
        self.superseded = 0  # readings discarded for a lower or equal sequence number
        self.replaced = 0  # readings overwritten by a higher sequence number

    def last_closed(self, dma: str) -> int | None:
        return self._dmas[dma].last_closed

    def to_dict(self) -> dict[str, Any]:
        """Watermarks, last closed nights and the open night buffers, for a checkpoint."""
        return {
            name: {
                "watermark": dma.watermark,
                "last_closed": dma.last_closed,
                "open": [
                    [night, [[ts, seq, value] for ts, (seq, value) in sorted(bucket.items())]]
                    for night, bucket in sorted(dma.open.items())
                ],
            }
            for name, dma in sorted(self._dmas.items())
        }

    def load(self, snap: Mapping[str, Any]) -> None:
        """Restore state written by `to_dict` into this (fresh) ingestor."""
        for name, d in snap.items():
            dma = self._dmas[name]
            dma.watermark = d["watermark"]
            dma.last_closed = d["last_closed"]
            dma.open = {
                int(night): {int(ts): (int(seq), float(value)) for ts, seq, value in rows}
                for night, rows in d["open"]
            }

    def feed(self, reading: Reading) -> list[NightValue]:
        try:
            dma = self._dmas[reading.dma]
        except KeyError:
            raise ValueError(f"unknown district {reading.dma!r}") from None
        out: list[NightValue] = []
        if dma.watermark is None or reading.ts > dma.watermark:
            dma.watermark = reading.ts
            if dma.open:
                out = self._close_ready(reading.dma, dma)
        night, tod = locate(reading.ts, dma.offset_s)
        if not NIGHT_START_S <= tod < NIGHT_END_S:
            self.outside_window += 1
            return out
        if dma.last_closed is not None and night <= dma.last_closed:
            self.late_dropped += 1
            return out
        bucket = dma.open.setdefault(night, {})
        current = bucket.get(reading.ts)
        if current is None or reading.seq > current[0]:
            if current is not None:
                self.replaced += 1
            bucket[reading.ts] = (reading.seq, reading.value)
        else:
            self.superseded += 1
        return out

    def flush(self) -> list[NightValue]:
        """Close every open night, in order, as at the end of a bounded stream."""
        out: list[NightValue] = []
        for name, dma in self._dmas.items():
            for night in sorted(dma.open):
                out.extend(self._emit(name, dma, night))
        return out

    def feed_all(self, readings: Iterable[Reading]) -> list[NightValue]:
        out: list[NightValue] = []
        for reading in readings:
            out.extend(self.feed(reading))
        out.extend(self.flush())
        return out

    def _close_ready(self, name: str, dma: _Dma) -> list[NightValue]:
        out: list[NightValue] = []
        assert dma.watermark is not None
        for night in sorted(dma.open):
            if dma.watermark > close_time(night, dma.offset_s):
                out.extend(self._emit(name, dma, night))
            else:
                break
        return out

    def _emit(self, name: str, dma: _Dma, night: int) -> list[NightValue]:
        out: list[NightValue] = []
        if dma.last_closed is not None:
            for gap in range(dma.last_closed + 1, night):
                out.append(NightValue(name, gap, math.nan, 0, False))
        bucket = dma.open.pop(night)
        # fsum over readings in time order: the value does not depend on arrival order.
        values = [bucket[ts][1] for ts in sorted(bucket)]
        n = len(values)
        value = math.fsum(values) / n if n else math.nan
        out.append(NightValue(name, night, value, n, n >= MIN_READINGS))
        dma.last_closed = night
        return out
