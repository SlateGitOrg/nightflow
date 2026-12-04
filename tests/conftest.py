from __future__ import annotations

import re

import pytest

from nightflow.config import Params
from nightflow.evaluate import Calibration, Evaluation, calibrate_on_twin, evaluate_fleet, run_fleet
from nightflow.gen import Fleet, generate_fleet
from nightflow.pipeline import Pipeline

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def plain(text: str) -> str:
    """Strip ANSI codes and collapse whitespace so assertions do not depend on the terminal."""
    return re.sub(r"\s+", " ", ANSI.sub("", text)).strip()


@pytest.fixture(scope="session")
def fleet() -> Fleet:
    return generate_fleet(21)


@pytest.fixture(scope="session")
def calibration() -> Calibration:
    return calibrate_on_twin(21)


@pytest.fixture(scope="session")
def params(calibration: Calibration) -> Params:
    return Params(k=0.5, h=calibration.h, auto_ack=True)


@pytest.fixture(scope="session")
def pipe(fleet: Fleet, params: Params) -> Pipeline:
    return run_fleet(fleet, params)


@pytest.fixture(scope="session")
def evaluation(fleet: Fleet, params: Params, calibration: Calibration) -> Evaluation:
    return evaluate_fleet(fleet, params, calibration)
