"""Fixtures: synthetic call history."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from make_calls import generate


@pytest.fixture(scope="session")
def calls():
    return generate(n_weeks=16, seed=2)
