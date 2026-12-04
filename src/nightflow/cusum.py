"""One-sided upper CUSUM with change-night and leak-size estimates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def cusum_path(
    z: list[float] | np.ndarray, k: float, h: float
) -> tuple[np.ndarray, int | None, int | None]:
    """Reference implementation on a whole series.

    Returns the statistic S, the index of the first alarm (S strictly above h) and the
    change estimate for that alarm (the first index after the last zero of S before it).
    """
    s = np.zeros(len(z))
    prev = 0.0
    for i, x in enumerate(z):
        prev = max(0.0, prev + float(x) - k)
        s[i] = prev
    over = np.flatnonzero(s > h)
    if over.size == 0:
        return s, None, None
    alarm = int(over[0])
    zeros = np.flatnonzero(s[:alarm] == 0.0)
    change = int(zeros[-1]) + 1 if zeros.size else 0
    return s, alarm, change


@dataclass(frozen=True)
class Alarm:
    dma: str
    night: int  # night the alarm was raised
    change_night: int  # estimated first night of the shift
    s: float
    z: float
    shift_sigma: float  # estimated mean shift in baseline sigmas
    shift_flow: float  # the same in L/s
    nights_since_change: int


class Cusum:
    """S = max(0, S + z - k); an alarm is raised when S passes h and none is open."""

    def __init__(self, k: float, h: float) -> None:
        self.k = k
        self.h = h
        self.s = 0.0
        self.change_night: int | None = None
        self.n_since_change = 0
        self.open = False

    def update(self, night: int, z: float) -> bool:
        """Advance S by one scored night. Returns True when a new alarm is raised."""
        self.s = max(0.0, self.s + z - self.k)
        if self.s == 0.0:
            self.change_night = None
            self.n_since_change = 0
        else:
            if self.change_night is None:
                self.change_night = night
            self.n_since_change += 1
        if self.s > self.h and not self.open:
            self.open = True
            return True
        return False

    def shift_estimate(self) -> float:
        """Mean shift implied by S over the nights since the change estimate."""
        if self.n_since_change == 0:
            return 0.0
        return self.k + self.s / self.n_since_change

    def acknowledge(self) -> None:
        """An operator closed the alarm: restart from zero."""
        self.s = 0.0
        self.change_night = None
        self.n_since_change = 0
        self.open = False

    def to_dict(self) -> dict[str, float | int | bool | None]:
        return {
            "s": self.s,
            "change_night": self.change_night,
            "n_since_change": self.n_since_change,
            "open": self.open,
        }

    def load(self, d: dict[str, float | int | bool | None]) -> None:
        cn = d["change_night"]
        self.s = float(d["s"] or 0.0)
        self.change_night = None if cn is None else int(cn)
        self.n_since_change = int(d["n_since_change"] or 0)
        self.open = bool(d["open"])
