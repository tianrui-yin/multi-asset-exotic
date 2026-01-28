"""Worst-of Phoenix Autocallable tests: boundary cases and Twin-Win."""

from __future__ import annotations

import math

import numpy as np
import pytest

from multi_asset_exotic.core import (
    MarketParams,
    MultiAssetGBM,
    build_constant_correlation,
)
from multi_asset_exotic.pricers import MCPricer
from multi_asset_exotic.products import WorstOfPhoenixAutocall


# ---------------------------------------------------------------------------
# Helpers and fixtures
# ---------------------------------------------------------------------------

def make_market(n: int = 5, rho: float = 0.3, vol: float = 0.25,
                r: float = 0.03, q: float = 0.02, S0: float = 100.0):
    return MarketParams.from_arrays(
        spots=[S0] * n,
        vols=[vol] * n,
        correlation=build_constant_correlation(n, rho),
        dividends=[q] * n,
        risk_free=r,
    )


@pytest.fixture
def market_3y_5assets():
    return make_market()


# typical 3y autocall with quarterly observations
N_OBS = 12
T_HORIZON = 3.0


def make_autocall(initial_spots, **kw) -> WorstOfPhoenixAutocall:
    """Default constructor used by several tests."""
    dt = T_HORIZON / N_OBS
    defaults = dict(
        notional=1.0,
        coupon_rate=0.02,        # 2% per quarter
        autocall_barrier=1.0,
        coupon_barrier=0.7,
        ki_barrier=0.5,
        initial_spots=tuple(initial_spots),
        observation_times=tuple((k + 1) * dt for k in range(N_OBS)),
        twin_win=False,
        memory_coupon=True,
    )
    defaults.update(kw)
    return WorstOfPhoenixAutocall(**defaults)


# ---------------------------------------------------------------------------
# Boundary / degenerate cases
# ---------------------------------------------------------------------------

class TestBoundaryReductions:
    def test_autocall_barrier_zero_immediate_redemption(self, market_3y_5assets):
        """If autocall barrier = 0, the path is redeemed at t_1 for sure."""
        product = make_autocall(
            initial_spots=[100.0] * 5,
            autocall_barrier=0.0,
            coupon_barrier=0.0,
            ki_barrier=0.0,
        )
        sim = MultiAssetGBM(market_3y_5assets, seed=1)
        pricer = MCPricer(sim)
        result = pricer.price(product, T=T_HORIZON,
                              n_paths=10_000, n_steps=N_OBS)
        # PV = (1 + c) * exp(-r * t_1)
        t1 = T_HORIZON / N_OBS
        expected = (1.0 + 0.02) * math.exp(-0.03 * t1)
        np.testing.assert_allclose(result.price, expected, atol=1e-10)

    def test_no_autocall_no_ki_zero_coupon_recovers_zcb(self, market_3y_5assets):
        """If autocall_barrier > 1 + epsilon (unreachable in practice we set 10),
        ki_barrier = 0, coupon = 0 -> path always reaches maturity returning N
        -> PV = N * exp(-rT) (zero-coupon bond).
        """
        product = make_autocall(
            initial_spots=[100.0] * 5,
            autocall_barrier=10.0,
            coupon_barrier=10.0,
            ki_barrier=0.0,
            coupon_rate=0.0,
        )
        sim = MultiAssetGBM(market_3y_5assets, seed=2)
        pricer = MCPricer(sim)
        result = pricer.price(product, T=T_HORIZON,
                              n_paths=10_000, n_steps=N_OBS)
        expected = math.exp(-0.03 * T_HORIZON)
        # large-N pure deterministic -> very tight tolerance
        np.testing.assert_allclose(result.price, expected, atol=1e-10)

    def test_high_ki_barrier_always_triggers(self, market_3y_5assets):
        """KI barrier so high that worst-of is always below at maturity
        -> the terminal payoff is always N * worst(T) for paths that don't autocall.
        Combined with autocall_barrier > all achievable -> PV ~ N * exp(-rT) * E[worst].
        """
        product = make_autocall(
            initial_spots=[100.0] * 5,
            autocall_barrier=10.0,    # unreachable
            coupon_barrier=10.0,
            ki_barrier=10.0,          # always knocked-in
            coupon_rate=0.0,
        )
        sim = MultiAssetGBM(market_3y_5assets, seed=3)
        pricer = MCPricer(sim)
        result = pricer.price(product, T=T_HORIZON,
                              n_paths=200_000, n_steps=N_OBS)

        # Direct comparison: compute E[exp(-rT) * worst-of perf] via independent MC
        sim2 = MultiAssetGBM(market_3y_5assets, seed=4)
        S_T = sim2.simulate_terminal(T=T_HORIZON, n_paths=200_000)
        perf = S_T / 100.0
        worst = perf.min(axis=1)
        target = math.exp(-0.03 * T_HORIZON) * worst.mean()
        combined_se = math.hypot(
            result.std_error,
            worst.std(ddof=1) / math.sqrt(200_000) * math.exp(-0.03 * T_HORIZON),
        )
        assert abs(result.price - target) <= 4.0 * combined_se


class TestCouponMechanics:
    def test_memory_increases_value_vs_no_memory(self, market_3y_5assets):
        """Memory coupon is strictly more valuable than non-memory:
        every payoff under no-memory is dominated by memory."""
        common = dict(
            initial_spots=tuple([100.0] * 5),
            coupon_rate=0.05,
            autocall_barrier=1.05,
            coupon_barrier=0.9,
            ki_barrier=0.6,
        )
        prod_mem = make_autocall(**common, memory_coupon=True)
        prod_no = make_autocall(**common, memory_coupon=False)
        sim_m = MultiAssetGBM(market_3y_5assets, seed=42)
        sim_n = MultiAssetGBM(market_3y_5assets, seed=42)
        res_m = MCPricer(sim_m).price(prod_mem, T=T_HORIZON,
                                      n_paths=50_000, n_steps=N_OBS)
        res_n = MCPricer(sim_n).price(prod_no, T=T_HORIZON,
                                      n_paths=50_000, n_steps=N_OBS)
        # Same seeds => same paths => path-by-path memory >= no-memory.
        # Hence mean(memory) >= mean(no-memory).
        assert res_m.price >= res_n.price - 1e-12

    def test_high_coupon_barrier_zero_coupons(self, market_3y_5assets):
        """If coupon barrier is unattainable, no coupon is ever paid; PV degenerates
        to a worst-of put structure (notional return or worst at maturity)."""
        product = make_autocall(
            initial_spots=[100.0] * 5,
            autocall_barrier=10.0,
            coupon_barrier=10.0,    # never triggered
            ki_barrier=0.5,
            coupon_rate=0.10,
        )
        sim = MultiAssetGBM(market_3y_5assets, seed=5)
        result = MCPricer(sim).price(product, T=T_HORIZON,
                                     n_paths=50_000, n_steps=N_OBS)
        # PV is bounded above by N exp(-rT) (notional)
        assert result.price <= math.exp(-0.03 * T_HORIZON)
        # PV is bounded below by E[exp(-rT) * worst(T)] (always KI'd region)
        # We just sanity-check positivity here.
        assert result.price > 0.0


class TestTwinWin:
    def test_twin_win_strictly_dominates_basic(self, market_3y_5assets):
        """Twin-Win adds positive payoff in the non-KI bounce region, so it
        must be >= the basic phoenix in expectation (pointwise dominance)."""
        kw = dict(initial_spots=tuple([100.0] * 5),
                  autocall_barrier=1.05,
                  coupon_barrier=0.8,
                  ki_barrier=0.6,
                  coupon_rate=0.05)
        prod_basic = make_autocall(**kw, twin_win=False)
        prod_twin = make_autocall(**kw, twin_win=True)
        sim_b = MultiAssetGBM(market_3y_5assets, seed=99)
        sim_t = MultiAssetGBM(market_3y_5assets, seed=99)
        res_b = MCPricer(sim_b).price(prod_basic, T=T_HORIZON,
                                      n_paths=50_000, n_steps=N_OBS)
        res_t = MCPricer(sim_t).price(prod_twin, T=T_HORIZON,
                                      n_paths=50_000, n_steps=N_OBS)
        # Twin-Win adds 1 + |w_T - 1| - 1 = |w_T - 1| on non-KI paths
        # so res_t.price > res_b.price (strictly positive on a positive-prob set)
        assert res_t.price > res_b.price


class TestMultiAssetSensitivities:
    def test_correlation_lowers_phoenix_price(self):
        """Lower correlation increases the dispersion of worst-of and hence
        increases probability of KI -> reduces the autocall value (issuer pays less).
        Long position in autocall = long correlation in worst-of sense."""
        prices = []
        for rho in [0.1, 0.5, 0.9]:
            mkt = make_market(rho=rho)
            product = make_autocall(initial_spots=[100.0] * 5)
            sim = MultiAssetGBM(mkt, seed=2024)
            result = MCPricer(sim).price(product, T=T_HORIZON,
                                         n_paths=80_000, n_steps=N_OBS)
            prices.append(result.price)
        # monotone increasing in rho (well-known: long autocall = long correlation)
        assert prices[0] < prices[1] < prices[2]

    def test_validates_invalid_barriers(self):
        with pytest.raises(ValueError):
            WorstOfPhoenixAutocall(
                notional=1.0, coupon_rate=0.02,
                autocall_barrier=0.5,   # < coupon_barrier => invalid
                coupon_barrier=0.7,
                ki_barrier=0.5,
                initial_spots=(100.0,),
                observation_times=(1.0,),
            )

    def test_off_grid_observation_raises(self, market_3y_5assets):
        """Observation date not on the uniform grid must raise, not silently
        round to a neighbouring node."""
        # T = 3, n_steps = 12 -> dt = 0.25. 0.4 is NOT a multiple of 0.25.
        product = WorstOfPhoenixAutocall(
            notional=1.0, coupon_rate=0.02,
            autocall_barrier=1.0, coupon_barrier=0.7, ki_barrier=0.5,
            initial_spots=tuple([100.0] * 5),
            observation_times=(0.4, 3.0),
        )
        sim = MultiAssetGBM(market_3y_5assets, seed=1)
        pricer = MCPricer(sim)
        with pytest.raises(ValueError, match="does not lie on the uniform grid"):
            pricer.price(product, T=T_HORIZON, n_paths=1_000, n_steps=N_OBS)
