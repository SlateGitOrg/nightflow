"""Calibration on an in-control twin fleet, and scoring of detectors against injected leaks."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from scipy.stats import beta

from .calibrate import BlockBootstrap, calibrate_h, siegmund_h
from .config import Params
from .cusum import Alarm
from .gen import Fleet, Leak, generate_fleet
from .pipeline import NightRecord, Pipeline
from .shewhart import shewhart_c

TWIN_SEED_OFFSET = 1000
DEFAULT_BLOCK = 28


def residual_series(records: list[NightRecord]) -> list[list[float]]:
    """Scored residuals per district, in night order."""
    by_dma: dict[str, list[float]] = defaultdict(list)
    for r in records:
        if r.status == "scored":
            by_dma[r.dma].append(r.z)
    return [by_dma[name] for name in sorted(by_dma)]


def leak_window(fleet: Fleet, leak: Leak) -> range:
    """Absolute night numbers on which a leak is running."""
    first = fleet.start_day + leak.start_night
    return range(first, first + leak.nights)


def run_fleet(
    fleet: Fleet, params: Params, keep_open: Callable[[Alarm], bool] | None = None
) -> Pipeline:
    pipe = Pipeline(fleet.config(), params, keep_open=keep_open)
    pipe.run(fleet.arrivals)
    return pipe


@dataclass(frozen=True)
class Calibration:
    h: float  # bootstrap threshold used for detection
    h_siegmund: float  # closed form for N(0, 1) residuals
    shewhart_c: float  # 1 - 1/arl0 quantile of the twin's in-control residuals
    twin_seed: int
    block: int
    residuals: int
    passes: list[tuple[float, float]]  # (gate threshold used, bootstrap threshold found)


def calibrate_on_twin(
    seed: int,
    k: float = 0.5,
    arl0: float = 365.0,
    runs: int = 20_000,
    block: int = DEFAULT_BLOCK,
    passes: int = 3,
    mc_seed: int = 0,
) -> Calibration:
    """Pick h from residuals of an in-control fleet generated with a different seed.

    The baseline only learns from nights with S below h/2, so the residuals depend on h.
    Each pass runs the twin with the current gate, calibrates h on its residuals by
    block bootstrap, and moves the gate halfway to the result.
    """
    twin_seed = seed + TWIN_SEED_OFFSET
    twin = generate_fleet(twin_seed, inject=False)
    gate = siegmund_h(k, arl0)
    history: list[tuple[float, float]] = []
    h = gate
    n_resid = 0
    c = 0.0
    for _ in range(passes):
        pipe = run_fleet(twin, Params(k=k, h=gate, auto_ack=True))
        series = residual_series(pipe.records)
        n_resid = sum(len(s) for s in series)
        c = float(np.quantile(np.concatenate(series), 1.0 - 1.0 / arl0))
        h = calibrate_h(k, arl0, BlockBootstrap(series, block), runs, mc_seed)
        history.append((gate, h))
        gate = 0.5 * (gate + h)
    return Calibration(h, siegmund_h(k, arl0), c, twin_seed, block, n_resid, history)


def clopper_pearson(k: int, n: int, confidence: float = 0.99) -> tuple[float, float]:
    """Exact binomial confidence interval for a proportion.

    Treats every trial as an independent Bernoulli draw; night residuals are serially
    correlated and alarms are acknowledged runs, so for alarm counts it is probably too narrow."""
    a = 1.0 - confidence
    lo = 0.0 if k == 0 else float(beta.ppf(a / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1.0 - a / 2.0, k + 1, n - k))
    return lo, hi


@dataclass(frozen=True)
class LeakOutcome:
    leak: Leak
    cusum_delay: int  # nights from the leak's first night to the first alarm, 1-based
    shewhart_delay: int  # Shewhart at the matched threshold c
    nominal_delay: int  # Shewhart at the N(0, 1) threshold
    cusum_detected: bool
    shewhart_detected: bool
    nominal_detected: bool


@dataclass(frozen=True)
class FalseAlarms:
    nights: int  # scored in-control district-nights
    cusum: int
    shewhart: int  # at the matched threshold
    nominal: int  # Shewhart at the N(0, 1) threshold
    expected: float  # nights / arl0
    ci_low: float  # Clopper-Pearson interval for the CUSUM rate, alarms per night
    ci_high: float
    confidence: float
    arl0: float

    @property
    def ratio(self) -> float:
        return self.cusum / self.expected if self.expected else float("inf")


def leak_outcomes(
    fleet: Fleet, records: list[NightRecord], c: float, c_nominal: float
) -> list[LeakOutcome]:
    """First alarm of each detector inside each leak's 90 nights; undetected is censored there.

    Shewhart alarms are recomputed from the residuals, so any threshold can be scored on
    the same run."""
    by_dma: dict[str, list[NightRecord]] = defaultdict(list)
    for r in records:
        by_dma[r.dma].append(r)
    out: list[LeakOutcome] = []
    for leak in fleet.leaks:
        first = {"cusum": 0, "shewhart": 0, "nominal": 0}
        for r in by_dma[leak.dma]:
            idx = r.night - fleet.start_day - leak.start_night
            if not 0 <= idx < leak.nights:
                continue
            hits = {
                "cusum": r.cusum_alarm,
                "shewhart": r.status == "scored" and r.z > c,
                "nominal": r.status == "scored" and r.z > c_nominal,
            }
            for name, hit in hits.items():
                if hit and not first[name]:
                    first[name] = idx + 1
        out.append(
            LeakOutcome(
                leak,
                first["cusum"] or leak.nights,
                first["shewhart"] or leak.nights,
                first["nominal"] or leak.nights,
                bool(first["cusum"]),
                bool(first["shewhart"]),
                bool(first["nominal"]),
            )
        )
    return sorted(out, key=lambda o: (o.leak.start_night, o.leak.dma))


def false_alarms(
    fleet: Fleet,
    records: list[NightRecord],
    c: float,
    c_nominal: float,
    arl0: float = 365.0,
    confidence: float = 0.99,
) -> FalseAlarms:
    """Alarms on nights where nothing was injected: every night of a district without a
    leak, and the nights before the leak starts in the others."""
    start = {leak.dma: leak.start_night for leak in fleet.leaks}
    nights = cusum = shew = nominal = 0
    for r in records:
        if r.status != "scored":
            continue
        if r.dma in start and r.night - fleet.start_day >= start[r.dma]:
            continue
        nights += 1
        cusum += r.cusum_alarm
        shew += r.z > c
        nominal += r.z > c_nominal
    lo, hi = clopper_pearson(cusum, nights, confidence)
    return FalseAlarms(nights, cusum, shew, nominal, nights / arl0, lo, hi, confidence, arl0)


def alarms_in_leak_windows(fleet: Fleet, alarms: list[Alarm]) -> list[tuple[Leak, Alarm | None]]:
    """The first alarm raised inside each leak's 90-night window, or None when there is none.

    A district that alarmed earlier (a false alarm) and was never acknowledged stays silent
    for the leak, so "the district has an alarm" is weaker than this."""
    out: list[tuple[Leak, Alarm | None]] = []
    for leak in fleet.leaks:
        window = leak_window(fleet, leak)
        hit = [a for a in alarms if a.dma == leak.dma and a.night in window]
        out.append((leak, min(hit, key=lambda a: a.night) if hit else None))
    return out


@dataclass(frozen=True)
class Evaluation:
    params: Params
    c: float  # Shewhart threshold with the same false-alarm rate as the CUSUM
    c_nominal: float  # N(0, 1) threshold, 2.777 at ARL0 = 365
    calibration: Calibration | None
    outcomes: list[LeakOutcome]
    false_alarms: FalseAlarms

    @property
    def cusum_total(self) -> int:
        return sum(o.cusum_delay for o in self.outcomes)

    @property
    def shewhart_total(self) -> int:
        return sum(o.shewhart_delay for o in self.outcomes)

    @property
    def nominal_total(self) -> int:
        return sum(o.nominal_delay for o in self.outcomes)


def evaluate_fleet(
    fleet: Fleet, params: Params, calibration: Calibration | None = None
) -> Evaluation:
    """Run the pipeline as an operator would and score it.

    False alarms are acknowledged on the spot. An alarm inside a leak's window is a true one:
    the crew confirms the leak and it stays open until the repair, so S keeps growing, the
    baseline keeps refusing the leak nights, and both detectors are scored against the same
    clean baseline. (Acknowledging a true alarm would reset S, let the baseline learn the
    leak after the guard gap, and make the Shewhart detector, which shares the baseline,
    miss leaks it would otherwise see.)

    The Shewhart threshold is the in-control quantile of the twin fleet's residuals, which
    gives it the same false-alarm rate as the CUSUM; the N(0, 1) value is scored beside it.
    """
    params = replace(params, auto_ack=True)
    windows = {leak.dma: leak_window(fleet, leak) for leak in fleet.leaks}

    def confirmed(alarm: Alarm) -> bool:
        window = windows.get(alarm.dma)
        return window is not None and alarm.night in window

    pipe = run_fleet(fleet, params, keep_open=confirmed)
    nominal = shewhart_c(params.shewhart_arl0)
    c = calibration.shewhart_c if calibration else nominal
    return Evaluation(
        params,
        c,
        nominal,
        calibration,
        leak_outcomes(fleet, pipe.records, c, nominal),
        false_alarms(fleet, pipe.records, c, nominal, params.shewhart_arl0),
    )
