"""Command line: calibrate, run, evaluate, gen."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Annotated

import typer

from .calibrate import arl1_table, calibrate_h, monte_carlo_arl, siegmund_arl, siegmund_h
from .config import Params, night_to_date
from .evaluate import alarms_in_leak_windows, calibrate_on_twin, evaluate_fleet, run_fleet
from .gen import generate_fleet, write_dataset
from .shewhart import shewhart_c

app = typer.Typer(add_completion=False, no_args_is_help=True, help=__doc__)


def _table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [
        max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(headers)
    ]
    lines = ["  ".join(h.rjust(w) for h, w in zip(headers, widths, strict=True))]
    lines += ["  ".join(c.rjust(w) for c, w in zip(r, widths, strict=True)) for r in rows]
    return "\n".join(lines)


@app.command()
def calibrate(
    k: float = typer.Option(0.5, help="CUSUM reference value in sigma units."),
    arl0: float = typer.Option(365.0, help="Target in-control ARL in nights."),
    runs: int = typer.Option(20_000, help="Monte Carlo runs per estimate."),
    seed: int = typer.Option(0, help="Monte Carlo seed."),
) -> None:
    """Find h for the target ARL0 by Monte Carlo and check it against Siegmund's formula."""
    h_mc = calibrate_h(k, arl0, runs=runs, seed=seed)
    h_s = siegmund_h(k, arl0)
    typer.echo(f"CUSUM k={k:g}, target ARL0={arl0:g} nights, {runs} runs per estimate, seed {seed}")
    typer.echo(
        f"Monte Carlo h : {h_mc:.3f}  (ARL0 at this h: {monte_carlo_arl(k, h_mc, runs, seed):.1f})"
    )
    typer.echo(f"Siegmund h    : {h_s:.3f}  (ARL0 at this h: {siegmund_arl(k, h_s):.1f})")
    typer.echo(f"Shewhart c    : {shewhart_c(arl0):.3f}  (same false-alarm rate per night)")
    typer.echo("")
    typer.echo(f"ARL1 in nights at Monte Carlo h={h_mc:.3f}, sustained shift from S=0")
    rows = [
        [f"{r.shift:g}", f"{r.monte_carlo:.1f}", f"{r.siegmund:.1f}"]
        for r in arl1_table(k, h_mc, runs, seed)
    ]
    typer.echo(_table(["shift (sigma)", "Monte Carlo", "Siegmund"], rows))


def _params(k: float, h: float | None, calibration_h: float | None) -> Params:
    chosen = h if h is not None else calibration_h
    assert chosen is not None
    return Params(k=k, h=chosen)


@app.command()
def run(
    seed: int = typer.Option(21, help="Fleet seed."),
    k: float = typer.Option(0.5),
    arl0: float = typer.Option(365.0),
    h: float | None = typer.Option(None, help="Skip calibration and use this threshold."),
    ack: bool = typer.Option(False, "--auto-ack", help="Acknowledge each alarm at once."),
    runs: int = typer.Option(20_000, help="Monte Carlo runs for calibration."),
) -> None:
    """Stream the seeded fleet through the pipeline and list the alarms."""
    fleet = generate_fleet(seed)
    cal = None if h is not None else calibrate_on_twin(seed, k, arl0, runs)
    params = replace(_params(k, h, cal.h if cal else None), auto_ack=ack)
    pipe = run_fleet(fleet, params)
    typer.echo(
        f"Fleet seed {seed}: {len(fleet.specs)} districts, {fleet.n_nights} nights, "
        f"{len(fleet.arrivals)} deliveries; k={params.k:g} h={params.h:.3f}"
    )
    rows = [
        [
            a.dma,
            night_to_date(a.night).isoformat(),
            night_to_date(a.change_night).isoformat(),
            str(a.nights_since_change),
            f"{a.shift_sigma:.2f}",
            f"{a.shift_flow:.2f}",
        ]
        for a in sorted(pipe.alarms, key=lambda a: (a.night, a.dma))
    ]
    typer.echo(f"{len(rows)} alarms")
    hit = sum(a is not None for _, a in alarms_in_leak_windows(fleet, pipe.alarms))
    typer.echo(f"{hit} of {len(fleet.leaks)} injected leaks alarmed inside their 90-night window")
    typer.echo(
        _table(
            ["dma", "alarm night", "change night", "nights", "shift (sigma)", "shift (L/s)"], rows
        )
    )


@app.command()
def evaluate(
    seed: int = typer.Option(21, help="Fleet seed."),
    k: float = typer.Option(0.5),
    arl0: float = typer.Option(365.0),
    h: float | None = typer.Option(None, help="Skip calibration and use this threshold."),
    runs: int = typer.Option(20_000, help="Monte Carlo runs for calibration."),
) -> None:
    """Detection delay per injected leak, CUSUM versus Shewhart, and the false-alarm check."""
    fleet = generate_fleet(seed)
    cal = None if h is not None else calibrate_on_twin(seed, k, arl0, runs)
    params = _params(k, h, cal.h if cal else None)
    ev = evaluate_fleet(fleet, params, cal)
    typer.echo(f"Fleet seed {seed}: {len(fleet.specs)} districts, {fleet.n_nights} nights")
    if cal:
        typer.echo(
            f"CUSUM k={k:g} h={params.h:.3f}: block-bootstrap ARL0={arl0:g} on the in-control "
            f"twin fleet (seed {cal.twin_seed}, {cal.residuals} residuals, block {cal.block}); "
            f"Siegmund h for N(0,1) is {cal.h_siegmund:.3f}"
        )
    else:
        typer.echo(f"CUSUM k={k:g} h={params.h:.3f} (given)")
    if cal:
        typer.echo(
            f"Shewhart c={ev.c:.3f}: the same in-control rate on the twin's residuals; "
            f"c={ev.c_nominal:.3f} is the N(0,1) value for one alarm a year"
        )
    else:
        typer.echo(f"Shewhart c={ev.c:.3f} (N(0,1) value for one alarm a year)")
    typer.echo("")
    rows = [
        [
            o.leak.dma,
            f"{o.leak.size_sigma:g}",
            str(o.leak.start_night),
            str(o.cusum_delay) + ("" if o.cusum_detected else "*"),
            str(o.shewhart_delay) + ("" if o.shewhart_detected else "*"),
            str(o.nominal_delay) + ("" if o.nominal_detected else "*"),
        ]
        for o in ev.outcomes
    ]
    typer.echo(
        _table(
            [
                "dma",
                "size (sigma)",
                "start night",
                "CUSUM delay",
                f"Shewhart c={ev.c:.2f}",
                f"Shewhart c={ev.c_nominal:.2f}",
            ],
            rows,
        )
    )
    typer.echo("delay in nights from the leak's first night; * = not detected in 90 nights")
    typer.echo(
        f"total delay: CUSUM {ev.cusum_total}, Shewhart c={ev.c:.2f} {ev.shewhart_total}, "
        f"Shewhart c={ev.c_nominal:.2f} {ev.nominal_total}"
    )
    fa = ev.false_alarms
    typer.echo("")
    typer.echo(f"False alarms over {fa.nights} in-control district-nights:")
    typer.echo(f"  CUSUM    {fa.cusum} observed, {fa.expected:.1f} expected at ARL0={fa.arl0:g}")
    typer.echo(
        f"  {fa.confidence:.0%} Clopper-Pearson interval for the CUSUM rate: "
        f"{fa.ci_low * 365:.2f} to {fa.ci_high * 365:.2f} per district-year (design 1.00)"
    )
    typer.echo(f"  Shewhart c={ev.c:.2f}: {fa.shewhart} observed")
    typer.echo(f"  Shewhart c={ev.c_nominal:.2f}: {fa.nominal} observed")


@app.command()
def gen(
    seed: int = typer.Option(21, help="Fleet seed."),
    out: Annotated[Path, typer.Option(help="Directory for the small data files.")] = Path("data"),
) -> None:
    """Write dmas.csv, ops_calendar.csv and injected_leaks.csv for a seed."""
    for path in write_dataset(generate_fleet(seed), out):
        typer.echo(str(path))


if __name__ == "__main__":
    app()
