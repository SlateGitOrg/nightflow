"""Per-district robust baseline with a guard gap and a learn-only-from-quiet-nights rule."""

from __future__ import annotations

from typing import Any

import numpy as np

MAD_SCALE = 1.4826


class Baseline:
    """Accepted night values keyed by night number.

    The estimate for night t uses the accepted nights in [t - guard - window + 1, t - guard],
    so the 28 nights it looks at end 21 nights before t and a leak that starts today cannot
    leak into its own baseline.
    """

    def __init__(
        self,
        window: int = 28,
        guard: int = 21,
        min_nights: int = 14,
        sigma_floor_frac: float = 0.02,
    ) -> None:
        self.window = window
        self.guard = guard
        self.min_nights = min_nights
        self.sigma_floor_frac = sigma_floor_frac
        self.values: dict[int, float] = {}
        self.last: tuple[float, float] | None = None

    def accept(self, night: int, value: float) -> None:
        self.values[night] = value

    def prune(self, current_night: int) -> None:
        """Drop nights that no later window can reach."""
        oldest = current_night - self.guard - self.window + 1
        for night in [n for n in self.values if n < oldest]:
            del self.values[night]

    def estimate(self, night: int) -> tuple[float, float] | None:
        """Return (median, sigma) for `night`.

        With fewer than `min_nights` accepted nights in the window (a long unacknowledged leak
        refuses most nights) the last good estimate is kept rather than learning from the
        suspicious nights. None means no estimate has ever been available.
        """
        hi = night - self.guard
        lo = hi - self.window + 1
        sample = [v for n, v in self.values.items() if lo <= n <= hi]
        if len(sample) < self.min_nights:
            return self.last
        arr = np.asarray(sample, dtype=float)
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med))) * MAD_SCALE
        sigma = max(mad, self.sigma_floor_frac * abs(med), 1e-9)
        self.last = (med, sigma)
        return self.last

    def to_dict(self) -> dict[str, Any]:
        return {
            "values": [[n, v] for n, v in sorted(self.values.items())],
            "last": list(self.last) if self.last else None,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any], **kwargs: Any) -> Baseline:
        base = cls(**kwargs)
        base.values = {int(n): float(v) for n, v in d["values"]}
        base.last = (float(d["last"][0]), float(d["last"][1])) if d["last"] else None
        return base
