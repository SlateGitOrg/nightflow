from __future__ import annotations

import numpy as np
import pytest

from nightflow.calibrate import (
    BlockBootstrap,
    arl1_table,
    calibrate_h,
    monte_carlo_arl,
    run_lengths,
    siegmund_arl,
    siegmund_h,
)


def test_siegmund_arl0_for_k_half_h_four():
    assert siegmund_arl(0.5, 4.0) == pytest.approx(338.0, abs=1.0)


def test_siegmund_zero_drift_uses_b_squared():
    assert siegmund_arl(0.5, 4.0, mu=0.5) == pytest.approx((4.0 + 1.166) ** 2)


def test_siegmund_h_inverts_the_arl():
    h = siegmund_h(0.5, 365.0)
    assert siegmund_arl(0.5, h) == pytest.approx(365.0, rel=1e-9)
    assert 4.0 <= h <= 4.15


def test_monte_carlo_matches_siegmund_within_five_percent():
    mc = monte_carlo_arl(0.5, 4.0, runs=20_000, seed=0)
    assert mc == pytest.approx(siegmund_arl(0.5, 4.0), rel=0.05)


def test_run_lengths_are_reproducible_and_one_based():
    a = run_lengths(0.5, 2.0, 500, seed=3)
    b = run_lengths(0.5, 2.0, 500, seed=3)
    assert (a == b).all()
    assert a.min() >= 1
    # A huge drift alarms at the first step.
    assert (run_lengths(0.0, 1.0, 50, seed=1, mu=50.0) == 1).all()


@pytest.fixture(scope="module")
def mc_h() -> float:
    return calibrate_h(0.5, 365.0, runs=20_000, seed=0)


def test_calibrated_h_for_arl0_365_lies_in_the_expected_band(mc_h):
    assert 4.0 <= mc_h <= 4.15
    assert monte_carlo_arl(0.5, mc_h, 20_000, 0) == pytest.approx(365.0, rel=0.03)


def test_arl1_at_the_calibrated_h(mc_h):
    rows = {r.shift: r for r in arl1_table(0.5, mc_h, runs=20_000, seed=0, shifts=(0.5, 1.0, 3.0))}
    assert 7.5 <= rows[1.0].monte_carlo <= 9.5
    assert 24 <= rows[0.5].monte_carlo <= 31
    assert rows[3.0].monte_carlo < 3.0
    # The closed form is accurate for small shifts and drifts above the simulation for 3 sigma.
    for shift in (0.5, 1.0):
        assert rows[shift].monte_carlo == pytest.approx(rows[shift].siegmund, rel=0.05)


def test_iid_bootstrap_of_normal_residuals_reproduces_the_normal_arl():
    pool = np.random.default_rng(5).standard_normal(500_000)
    draw = BlockBootstrap([pool], block=1)
    assert monte_carlo_arl(0.5, 4.0, 10_000, 0, draw) == pytest.approx(338.0, rel=0.08)


def test_serial_correlation_in_the_residuals_shortens_the_arl_only_with_blocks():
    """Residuals that share a slowly moving error alarm more often than independent ones,
    and only a block bootstrap sees it."""
    rng = np.random.default_rng(11)
    series = []
    for _ in range(40):
        drift = np.convolve(rng.standard_normal(340), np.ones(28) / 28, mode="valid") * 4.0
        series.append(drift[:300] + rng.standard_normal(300) * 0.8)
    iid = monte_carlo_arl(0.5, 4.0, 6_000, 1, BlockBootstrap(series, block=1))
    blocked = monte_carlo_arl(0.5, 4.0, 6_000, 1, BlockBootstrap(series, block=28))
    assert blocked < 0.8 * iid


def test_block_bootstrap_rejects_series_shorter_than_the_block():
    with pytest.raises(ValueError):
        BlockBootstrap([[1.0, 2.0]], block=5)


def test_calibrating_on_heavier_residuals_raises_h():
    rng = np.random.default_rng(2)
    wide = rng.standard_normal(20_000) * 1.3
    h = calibrate_h(0.5, 365.0, BlockBootstrap([wide], block=1), runs=6_000, seed=0)
    assert h > 5.5
