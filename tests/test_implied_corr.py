"""Implied correlation round-trip and correlation-skew sanity tests."""

from __future__ import annotations

import numpy as np
import pytest

from multi_asset_exotic.core import (
    MarketParams,
    MultiAssetGBM,
    build_constant_correlation,
)
from multi_asset_exotic.pricers import (
    MCPricer,
    correlation_skew,
    implied_correlation_constant,
)
from multi_asset_exotic.products import BasketCall


@pytest.fixture
def base_5asset_market():
    return MarketParams.from_arrays(
        spots=[100.0] * 5,
        vols=[0.25] * 5,
        correlation=build_constant_correlation(5, 0.3),
        dividends=[0.02] * 5,
        risk_free=0.03,
    )


class TestImpliedCorrelationRoundTrip:
    def test_recovers_input_rho(self, base_5asset_market):
        """Price a basket at rho=0.4, then invert; we should recover ~0.4."""
        n = base_5asset_market.n_assets
        rho_true = 0.4
        corr_true = build_constant_correlation(n, rho_true)
        mkt_true = MarketParams(
            assets=base_5asset_market.assets,
            correlation=corr_true,
            risk_free=base_5asset_market.risk_free,
        )
        sim = MultiAssetGBM(mkt_true, seed=12345)
        weights = (0.2,) * 5
        basket = BasketCall(weights=weights, strike=100.0)
        price_true = MCPricer(sim).price(basket, T=1.0, n_paths=100_000).price

        result = implied_correlation_constant(
            product=basket,
            base_market=base_5asset_market,
            target_price=price_true,
            T=1.0,
            n_paths=100_000,
            seed=12345,
        )
        np.testing.assert_allclose(result.rho_implied, rho_true, atol=2e-3)

    def test_recovers_various_rho(self, base_5asset_market):
        for rho_true in [-0.1, 0.0, 0.2, 0.6, 0.85]:
            n = base_5asset_market.n_assets
            corr = build_constant_correlation(n, rho_true)
            mkt = MarketParams(assets=base_5asset_market.assets,
                               correlation=corr, risk_free=base_5asset_market.risk_free)
            sim = MultiAssetGBM(mkt, seed=777)
            basket = BasketCall(weights=(0.2,) * 5, strike=100.0)
            price = MCPricer(sim).price(basket, T=1.0, n_paths=50_000).price

            result = implied_correlation_constant(
                product=basket, base_market=base_5asset_market,
                target_price=price, T=1.0, n_paths=50_000, seed=777,
            )
            assert abs(result.rho_implied - rho_true) < 5e-3, (
                f"rho_true={rho_true}, rho_imp={result.rho_implied}"
            )


class TestCorrelationSkew:
    def test_skew_grid(self, base_5asset_market):
        """Generate market prices from rho=0.4, then a strike-dependent skew
        should appear close to flat. Tests the API plumbs end-to-end."""
        n = base_5asset_market.n_assets
        rho_true = 0.4
        corr = build_constant_correlation(n, rho_true)
        mkt = MarketParams(assets=base_5asset_market.assets,
                           correlation=corr, risk_free=base_5asset_market.risk_free)
        strikes = [90.0, 100.0, 110.0]
        prices: dict[float, float] = {}
        for K in strikes:
            # rebuild the simulator for each strike so the same paths are
            # consumed as during inversion (which also uses seed=555)
            sim = MultiAssetGBM(mkt, seed=555)
            pricer = MCPricer(sim)
            basket = BasketCall(weights=(0.2,) * 5, strike=K)
            prices[K] = pricer.price(basket, T=1.0, n_paths=50_000).price

        skew = correlation_skew(
            product_factory=lambda K: BasketCall(weights=(0.2,) * 5, strike=K),
            base_market=base_5asset_market,
            market_prices=prices,
            T=1.0,
            n_paths=50_000,
            seed=555,
        )
        for K in strikes:
            assert abs(skew[K] - rho_true) < 8e-3, (
                f"K={K}, rho_skew={skew[K]}, rho_true={rho_true}"
            )


class TestBracketing:
    def test_unreachable_target_raises(self, base_5asset_market):
        basket = BasketCall(weights=(0.2,) * 5, strike=100.0)
        with pytest.raises(ValueError, match="not bracketed"):
            implied_correlation_constant(
                product=basket,
                base_market=base_5asset_market,
                target_price=-1.0,  # impossible
                T=1.0, n_paths=10_000, seed=0,
            )
