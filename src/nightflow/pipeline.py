"""The streaming pipeline: ingest, baseline, CUSUM and Shewhart on one residual stream."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, NamedTuple

from . import checkpoint
from .baseline import Baseline
from .config import Config, Params, is_weekend
from .cusum import Alarm, Cusum
from .ingest import Ingestor, NightValue, Reading
from .shewhart import shewhart_alarm, shewhart_c


class NightRecord(NamedTuple):
    """What the pipeline did with one closed night."""

    dma: str
    night: int
    value: float
    status: str  # scored | warmup | no-baseline | held-ops | held-incomplete
    z: float
    s: float
    cusum_alarm: bool
    shewhart_alarm: bool


@dataclass
class _State:
    baseline: Baseline
    cusum: Cusum
    first_night: int | None = None
    open_alarm: Alarm | None = None


@dataclass
class Pipeline:
    config: Config
    params: Params
    alarms: list[Alarm] = field(default_factory=list)
    records: list[NightRecord] = field(default_factory=list)
    states: dict[str, _State] = field(default_factory=dict)
    # With auto_ack, alarms this predicate accepts stay open (a confirmed leak, not yet repaired).
    keep_open: Callable[[Alarm], bool] | None = None
    ingest: Ingestor = field(init=False)
    c: float = field(init=False)

    def __post_init__(self) -> None:
        self.ingest = Ingestor(self.config.offsets_min)
        self.c = shewhart_c(self.params.shewhart_arl0)

    # ------------------------------------------------------------------ streaming

    def feed(self, reading: Reading) -> list[Alarm]:
        raised: list[Alarm] = []
        for night in self.ingest.feed(reading):
            raised.extend(self._on_night(night))
        return raised

    def flush(self) -> list[Alarm]:
        raised: list[Alarm] = []
        for night in self.ingest.flush():
            raised.extend(self._on_night(night))
        return raised

    def run(self, readings: Iterable[Reading]) -> list[Alarm]:
        for reading in readings:
            self.feed(reading)
        self.flush()
        return self.alarms

    def acknowledge(self, dma: str) -> None:
        st = self.states[dma]
        st.cusum.acknowledge()
        st.open_alarm = None

    # ------------------------------------------------------------------ one night

    def _state(self, dma: str) -> _State:
        st = self.states.get(dma)
        if st is None:
            p = self.params
            st = _State(
                Baseline(p.window, p.guard, p.min_baseline, p.sigma_floor_frac),
                Cusum(p.k, p.h),
            )
            self.states[dma] = st
        return st

    def _record(self, nv: NightValue, status: str, st: _State, z: float = math.nan) -> None:
        self.records.append(
            NightRecord(nv.dma, nv.night, nv.value, status, z, st.cusum.s, False, False)
        )

    def _on_night(self, nv: NightValue) -> list[Alarm]:
        p = self.params
        st = self._state(nv.dma)
        if st.first_night is None:
            st.first_night = nv.night
        st.baseline.prune(nv.night)
        if (nv.dma, nv.night) in self.config.ops:
            self._record(nv, "held-ops", st)
            return []
        if not nv.complete:
            self._record(nv, "held-incomplete", st)
            return []
        value = nv.value / (1.0 + p.weekend_uplift * is_weekend(nv.night))
        if nv.night - st.first_night < p.warmup_nights:
            st.baseline.accept(nv.night, value)
            self._record(nv, "warmup", st)
            return []
        est = st.baseline.estimate(nv.night)
        if est is None:
            # Too little history to score: learn from the night rather than deadlock.
            st.baseline.accept(nv.night, value)
            self._record(nv, "no-baseline", st)
            return []
        med, sigma = est
        z = (value - med) / sigma
        raised = st.cusum.update(nv.night, z)
        shew = shewhart_alarm(z, self.c)
        if st.cusum.s < p.h / 2.0:
            st.baseline.accept(nv.night, value)
        out: list[Alarm] = []
        alarm: Alarm | None = None
        if raised:
            alarm = Alarm(
                nv.dma,
                nv.night,
                st.cusum.change_night if st.cusum.change_night is not None else nv.night,
                st.cusum.s,
                z,
                st.cusum.shift_estimate(),
                st.cusum.shift_estimate() * sigma,
                st.cusum.n_since_change,
            )
            self.alarms.append(alarm)
            out.append(alarm)
            st.open_alarm = alarm
        self.records.append(
            NightRecord(nv.dma, nv.night, nv.value, "scored", z, st.cusum.s, raised, shew)
        )
        if alarm is not None and p.auto_ack and not (self.keep_open and self.keep_open(alarm)):
            self.acknowledge(nv.dma)
        return out

    # ------------------------------------------------------------------ checkpoint

    def snapshot(self) -> dict[str, Any]:
        return checkpoint.snapshot(self)

    @classmethod
    def restore(cls, config: Config, params: Params, snap: dict[str, Any]) -> Pipeline:
        """Rebuild a pipeline from a snapshot and continue the stream from the cut.

        The snapshot holds every district's open night buffers and watermark, so readings
        that arrived before the cut are not needed again. Replaying the log from the start
        also works: readings for closed nights are dropped, and readings for open nights
        are idempotent upserts."""
        if snap["params"] != params.to_dict():
            raise ValueError("checkpoint was written with different parameters")
        pipe = cls(config, params)
        for name, d in snap["dmas"].items():
            st = pipe._state(name)
            st.first_night = d["first_night"]
            st.baseline = Baseline.from_dict(
                d["baseline"],
                window=params.window,
                guard=params.guard,
                min_nights=params.min_baseline,
                sigma_floor_frac=params.sigma_floor_frac,
            )
            st.cusum.load(d["cusum"])
            st.open_alarm = checkpoint.alarm_from_dict(d["open_alarm"]) if d["open_alarm"] else None
        pipe.ingest.load(snap["ingest"])
        pipe.alarms = [checkpoint.alarm_from_dict(a) for a in snap["alarms"]]
        return pipe
