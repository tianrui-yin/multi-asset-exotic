"""Shared pytest fixtures."""

from __future__ import annotations

import pytest

from multi_asset_exotic.core import MarketParams, build_constant_correlation


@pytest.fixture
def toy_market_5assets() -> MarketParams:
    """5 identical assets, constant correlation 0.3."""
    n = 5
    return MarketParams.from_arrays(
        spots=[100.0] * n,
        vols=[0.20] * n,
        correlation=build_constant_correlation(n, 0.3),
        dividends=[0.02] * n,
        risk_free=0.02,
    )
