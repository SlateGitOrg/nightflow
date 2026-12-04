from __future__ import annotations

from typer.testing import CliRunner

from nightflow.cli import app

from .conftest import plain

runner = CliRunner()


def test_calibrate_prints_both_thresholds_and_the_arl1_table():
    res = runner.invoke(app, ["calibrate", "--k", "0.5", "--arl0", "365", "--runs", "4000"])
    assert res.exit_code == 0, res.output
    out = plain(res.output)
    assert "Siegmund h : 4.074" in out
    assert "Shewhart c : 2.777" in out
    assert "shift (sigma) Monte Carlo Siegmund" in out
    rows = [ln for ln in res.output.splitlines() if ln.strip().startswith(("0.5 ", "1 ", "3 "))]
    assert len(rows) == 3


def test_run_with_a_given_h_lists_open_alarms_per_district():
    res = runner.invoke(app, ["run", "--seed", "21", "--h", "7.2"])
    assert res.exit_code == 0, res.output
    out = plain(res.output)
    assert "Fleet seed 21: 40 districts, 365 nights" in out
    assert "dma alarm night change night" in out
    lines = [ln for ln in res.output.splitlines() if ln.startswith("DMA-")]
    assert 12 <= len(lines) <= 40
    assert len({ln.split()[0] for ln in lines}) == len(lines)


def test_evaluate_with_a_given_h_prints_the_comparison_and_the_interval():
    res = runner.invoke(app, ["evaluate", "--seed", "21", "--h", "7.2"])
    assert res.exit_code == 0, res.output
    out = plain(res.output)
    assert "CUSUM k=0.5 h=7.200 (given)" in out
    assert "Shewhart c=2.777" in out
    assert "total delay: CUSUM" in out
    assert "99% Clopper-Pearson interval for the CUSUM rate" in out
    assert len([ln for ln in res.output.splitlines() if ln.startswith("DMA-")]) == 12


def test_gen_writes_the_three_files(tmp_path):
    res = runner.invoke(app, ["gen", "--seed", "21", "--out", str(tmp_path)])
    assert res.exit_code == 0, res.output
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "dmas.csv",
        "injected_leaks.csv",
        "ops_calendar.csv",
    ]
