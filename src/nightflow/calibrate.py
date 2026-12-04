"""Threshold calibration: Monte Carlo ARL, Siegmund's approximation and bisection on h."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy.optimize import brentq

SHIFTS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)


class Draw(Protocol):
    """Source of in-control standardised residuals for Monte Carlo runs."""

    def start(self, runs: int) -> None: ...

    def __call__(self, rng: np.random.Generator, ids: np.ndarray) -> np.ndarray:
        """One residual for each run in `ids` (the runs still going)."""
        ...


class NormalDraw:
    """Independent N(0, 1) residuals."""

    def start(self, runs: int) -> None:
        return None

    def __call__(self, rng: np.random.Generator, ids: np.ndarray) -> np.ndarray:
        return rng.standard_normal(ids.size)


class BlockBootstrap:
    """Moving-block bootstrap of observed in-control residuals.

    `series` holds one residual sequence per district. Each simulated run strings together
    blocks of `block` consecutive residuals taken from random places in random districts.
    With `block=1` this is the plain iid bootstrap; a longer block keeps the serial
    correlation that a shared baseline puts into the residuals.
    """

    def __init__(self, series: Sequence[Sequence[float]], block: int = 28) -> None:
        parts = [np.asarray(s, dtype=float) for s in series if len(s) >= block]
        if not parts:
            raise ValueError("no residual series as long as the block")
        self.block = block
        self._flat = np.concatenate(parts)
        starts: list[np.ndarray] = []
        offset = 0
        for part in parts:
            starts.append(np.arange(offset, offset + len(part) - block + 1))
            offset += len(part)
        self._starts = np.concatenate(starts)
        self._cur = np.zeros(0, dtype=np.int64)
        self._left = np.zeros(0, dtype=np.int64)

    def start(self, runs: int) -> None:
        self._cur = np.zeros(runs, dtype=np.int64)
        self._left = np.zeros(runs, dtype=np.int64)

    def __call__(self, rng: np.random.Generator, ids: np.ndarray) -> np.ndarray:
        fresh = ids[self._left[ids] == 0]
        if fresh.size:
            self._cur[fresh] = self._starts[rng.integers(0, self._starts.size, fresh.size)]
            self._left[fresh] = self.block
        out = self._flat[self._cur[ids]]
        self._cur[ids] += 1
        self._left[ids] -= 1
        return out


def siegmund_arl(k: float, h: float, mu: float = 0.0) -> float:
    """Siegmund's approximation to the one-sided CUSUM ARL for mean mu (unit variance)."""
    b = h + 1.166
    d = mu - k
    if abs(d) < 1e-9:
        return b * b
    return (math.exp(-2.0 * d * b) + 2.0 * d * b - 1.0) / (2.0 * d * d)


def siegmund_h(k: float, arl0: float) -> float:
    """Threshold whose Siegmund ARL0 equals `arl0`."""
    return float(brentq(lambda h: siegmund_arl(k, h) - arl0, 0.05, 40.0, xtol=1e-10))


def run_lengths(
    k: float,
    h: float,
    runs: int,
    seed: int,
    draw: Draw | None = None,
    mu: float = 0.0,
    max_steps: int = 200_000,
) -> np.ndarray:
    """Vectorised first-passage times (1-based) of S = max(0, S + x - k) above h.

    Finished runs are dropped from the working arrays, so the cost is the sum of run
    lengths rather than runs times the longest run. Runs still going at `max_steps` are
    censored at that value.
    """
    rng = np.random.default_rng(seed)
    draw = draw or NormalDraw()
    draw.start(runs)
    s = np.zeros(runs)
    active = np.arange(runs)
    lengths = np.full(runs, max_steps, dtype=np.int64)
    for t in range(1, max_steps + 1):
        s = np.maximum(0.0, s + draw(rng, active) + mu - k)
        hit = s > h
        if hit.any():
            lengths[active[hit]] = t
            keep = ~hit
            s = s[keep]
            active = active[keep]
            if s.size == 0:
                break
    return lengths


def monte_carlo_arl(
    k: float,
    h: float,
    runs: int = 20_000,
    seed: int = 0,
    draw: Draw | None = None,
    mu: float = 0.0,
) -> float:
    return float(run_lengths(k, h, runs, seed, draw, mu).mean())


def calibrate_h(
    k: float,
    arl0: float = 365.0,
    draw: Draw | None = None,
    runs: int = 20_000,
    seed: int = 0,
    iterations: int = 12,
) -> float:
    """Bisection on h until the Monte Carlo in-control ARL meets the target."""
    guess = siegmund_h(k, arl0)
    lo, hi = max(0.05, guess - 1.5), guess + 3.0
    while monte_carlo_arl(k, lo, runs, seed, draw) > arl0 and lo > 0.06:
        lo = max(0.05, lo / 2.0)
    while monte_carlo_arl(k, hi, runs, seed, draw) < arl0:
        hi *= 1.5
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        if monte_carlo_arl(k, mid, runs, seed, draw) < arl0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@dataclass(frozen=True)
class Arl1Row:
    shift: float
    monte_carlo: float
    siegmund: float


def arl1_table(
    k: float,
    h: float,
    runs: int = 20_000,
    seed: int = 0,
    shifts: tuple[float, ...] = SHIFTS,
) -> list[Arl1Row]:
    """ARL after a sustained shift of `shift` sigmas, from S = 0, under N(mu, 1)."""
    return [
        Arl1Row(m, monte_carlo_arl(k, h, runs, seed, NormalDraw(), m), siegmund_arl(k, h, m))
        for m in shifts
    ]
