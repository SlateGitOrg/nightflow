"""Shewhart comparison detector: alarm on any single night with z above c."""

from __future__ import annotations

from scipy.stats import norm


def shewhart_c(arl0: float = 365.0) -> float:
    """Threshold with the same one-sided in-control alarm rate, 1 / arl0 per night."""
    return float(norm.ppf(1.0 - 1.0 / arl0))


def shewhart_alarm(z: float, c: float) -> bool:
    return z > c
