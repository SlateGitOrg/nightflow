"""Per-district state snapshots as JSON."""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

from .cusum import Alarm

if TYPE_CHECKING:
    from .pipeline import Pipeline

VERSION = 2


def snapshot(pipe: Pipeline) -> dict[str, Any]:
    """Everything needed to continue from the cut: baseline windows, S, open alarms, last closed
    nights, and the ingest buffers (open nights and watermarks)."""
    dmas: dict[str, Any] = {}
    for name in sorted(pipe.states):
        st = pipe.states[name]
        dmas[name] = {
            "first_night": st.first_night,
            "last_closed": pipe.ingest.last_closed(name),
            "baseline": st.baseline.to_dict(),
            "cusum": st.cusum.to_dict(),
            "open_alarm": asdict(st.open_alarm) if st.open_alarm else None,
        }
    return {
        "version": VERSION,
        "params": pipe.params.to_dict(),
        "dmas": dmas,
        "ingest": pipe.ingest.to_dict(),
        "alarms": [asdict(a) for a in pipe.alarms],
    }


def dumps(snap: dict[str, Any]) -> str:
    return json.dumps(snap, sort_keys=True, indent=1)


def loads(text: str) -> dict[str, Any]:
    snap = json.loads(text)
    if snap.get("version") != VERSION:
        raise ValueError(f"unsupported checkpoint version {snap.get('version')!r}")
    return snap


def alarm_from_dict(d: dict[str, Any]) -> Alarm:
    return Alarm(**d)
