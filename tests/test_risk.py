"""Tests for correlation Greeks and stress."""

from __future__ import annotations

import numpy as np

from multi_asset_exotic.core import (
    MarketParams,
    MultiAssetGBM,
    build_constant_correlation,
)
from multi_asset_exotic.pricers import MCPricer
from multi_asset_exotic.products import BestOfCall, WorstOfCall
from multi_asset_exotic.risk import (
    correlation_parallel_stress,
    correlation_vega,
    pairwise_correlation_greeks,
)


def _build_market(n=5, rho=0.3):
    return MarketParams.from_arrays(
        spots=[100.0] * n,
        vols=[0.25] * n,
        correlation=build_constant_correlation(n, rho),
        dividends=[0.02] * n,
        risk_free=0.03,
    )


def _make_price_fn(product, T=1.0, n_paths=80_000, seed=42, n_steps=None):
    """Closure that prices a product given a (potentially repaired) MarketParams."""
    def price_fn(market: MarketParams) -> float:
        sim = MultiAssetGBM(market, seed=seed)
        res = MCPricer(sim).price(product, T=T, n_paths=n_paths, n_steps=n_steps)
        return res.price
    return price_fn


class TestCorrelationVega:
    def test_worst_of_call_long_correlation(self):
        """Worst-of call: positive correlation vega (price increases with rho)."""
        market = _build_market(rho=0.3)
        product = WorstOfCall(strike=100.0)
        price_fn = _make_price_fn(product)
        vega = correlation_vega(price_fn, market, bump_size=0.05)
        assert vega > 0.0, f"Worst-of call should be long correlation, got vega={vega}"

    def test_best_of_call_short_correlation(self):
        """Best-of call: negative correlation vega."""
        market = _build_market(rho=0.3)
        product = BestOfCall(strike=100.0)
        price_fn = _make_price_fn(product)
        vega = correlation_vega(price_fn, market, bump_size=0.05)
        assert vega < 0.0, f"Best-of call should be short correlation, got vega={vega}"


class TestPairwiseGreeks:
    def test_symmetric_and_zero_diagonal(self):
        market = _build_market(n=3, rho=0.3)
        product = WorstOfCall(strike=100.0)
        price_fn = _make_price_fn(product, n_paths=30_000)
        G = pairwise_correlation_greeks(price_fn, market, bump_size=0.05)
        assert G.shape == (3, 3)
        np.testing.assert_allclose(np.diag(G), 0.0)
        np.testing.assert_allclose(G, G.T, atol=1e-12)

    def test_all_off_diagonal_positive_for_worst_of_call(self):
        """For an exchangeable market and worst-of call, all rho_{ij} Greeks
        are positive (long correlation across every pair)."""
        market = _build_market(n=3, rho=0.3)
        product = WorstOfCall(strike=100.0)
        price_fn = _make_price_fn(product, n_paths=30_000)
        G = pairwise_correlation_greeks(price_fn, market, bump_size=0.05)
        off = G[~np.eye(3, dtype=bool)]
        assert (off > 0.0).all(), f"off-diagonal not all positive:\n{G}"


class TestCorrelationStress:
    def test_monotone_in_shift_for_worst_of_call(self):
        """Worst-of call price increases monotonically as the correlation is
        shifted upward (assuming PSD is preserved)."""
        market = _build_market(n=5, rho=0.2)
        product = WorstOfCall(strike=100.0)
        price_fn = _make_price_fn(product, n_paths=80_000, seed=314)
        shifts = [-0.1, -0.05, 0.0, 0.05, 0.1]
        results = correlation_parallel_stress(price_fn, market, shifts)
        # extract ordered prices
        prices = [results[s] for s in shifts]
        # check monotonicity (allow tiny MC noise)
        diffs = np.diff(prices)
        assert (diffs > -1e-3).all(), (
            f"prices not monotone: {prices}, diffs {diffs}"
        )
