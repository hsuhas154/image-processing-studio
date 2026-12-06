"""Shared fixtures. Real satellite data is never required by the default test run."""

import numpy as np
import pytest


@pytest.fixture
def rng() -> np.random.Generator:
    """Seeded generator so every test is deterministic."""
    return np.random.default_rng(20260807)
