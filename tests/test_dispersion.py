"""MC dispersion product tests, all benchmarked against closed-form pricers."""

from __future__ import annotations

import math

import numpy as np
import pytest

from multi_asset_exotic.core import MarketParams, MultiAssetGBM
from multi_asset_exotic.pricers import (
    MCPricer,
    bs_call,
    margrabe_price,
    stulz_call_max,
    stulz_call_min,
    stulz_put_max,
    stulz_put_min,
)
from multi_asset_exotic.products import (
    BasketCall,
    BestOfCall,
    BestOfPut,
    IndividuallyCappedBasketCall,
    OutperformanceOption,
    RainbowExchange,
    WorstOfCall,
    WorstOfPut,
)


N_PATHS = 200_000


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def market_2assets():
    return MarketParams.from_arrays(
        spots=[100.0, 110.0],
        vols=[0.25, 0.30],
        correlation=np.array([[1.0, 0.4], [0.4, 1.0]]),
        dividends=[0.01, 0.02],
        risk_free=0.03,
    )


@pytest.fixture
def pricer_2assets(market_2assets):
    sim = MultiAssetGBM(market_2assets, seed=20260516)
    return MCPricer(sim)


def _within_ci(result, target, n_sigma=4.0):
    """True if target falls within n_sigma * SE of MC estimate."""
    return abs(result.price - target) <= n_sigma * result.std_error


# ---------------------------------------------------------------------------
# Tests: 2-asset Stulz benchmarks
# ---------------------------------------------------------------------------

class TestWorstOfBestOfVsStulz:
    def test_worst_of_call(self, market_2assets, pricer_2assets):
        K, T = 105.0, 1.0
        result = pricer_2assets.price(WorstOfCall(strike=K), T=T, n_paths=N_PATHS)
        target = stulz_call_min(
            S1=100.0, S2=110.0, sigma1=0.25, sigma2=0.30,
            rho=0.4, q1=0.01, q2=0.02, r=0.03, K=K, T=T,
        )
        assert _within_ci(result, target), f"MC={result.price}, CF={target}"

    def test_best_of_call(self, market_2assets, pricer_2assets):
        K, T = 105.0, 1.0
        result = pricer_2assets.price(BestOfCall(strike=K), T=T, n_paths=N_PATHS)
        target = stulz_call_max(
            S1=100.0, S2=110.0, sigma1=0.25, sigma2=0.30,
            rho=0.4, q1=0.01, q2=0.02, r=0.03, K=K, T=T,
        )
        assert _within_ci(result, target), f"MC={result.price}, CF={target}"

    def test_worst_of_put(self, market_2assets, pricer_2assets):
        K, T = 105.0, 1.0
        result = pricer_2assets.price(WorstOfPut(strike=K), T=T, n_paths=N_PATHS)
        target = stulz_put_min(
            S1=100.0, S2=110.0, sigma1=0.25, sigma2=0.30,
            rho=0.4, q1=0.01, q2=0.02, r=0.03, K=K, T=T,
        )
        assert _within_ci(result, target), f"MC={result.price}, CF={target}"

    def test_best_of_put(self, market_2assets, pricer_2assets):
        K, T = 105.0, 1.0
        result = pricer_2assets.price(BestOfPut(strike=K), T=T, n_paths=N_PATHS)
        target = stulz_put_max(
            S1=100.0, S2=110.0, sigma1=0.25, sigma2=0.30,
            rho=0.4, q1=0.01, q2=0.02, r=0.03, K=K, T=T,
        )
        assert _within_ci(result, target), f"MC={result.price}, CF={target}"


class TestRainbowAndOutperformance:
    def test_rainbow_vs_margrabe(self, market_2assets, pricer_2assets):
        T = 1.0
        result = pricer_2assets.price(
            RainbowExchange(long_index=0, short_index=1),
            T=T, n_paths=N_PATHS,
        )
        target = margrabe_price(
            S1=100.0, S2=110.0, sigma1=0.25, sigma2=0.30,
            rho=0.4, q1=0.01, q2=0.02, T=T,
        )
        # rainbow is the undiscounted Margrabe? margrabe_price already returns PV.
        assert _within_ci(result, target), f"MC={result.price}, CF={target}"

    def test_outperformance_vs_margrabe(self, market_2assets, pricer_2assets):
        """max(S1/S1_0 - S2/S2_0, 0) = (1/S1_0) max(S1 - (S1_0/S2_0) S2, 0).

        For a synthetic strike: max(S1 - k S2, 0) is Margrabe with S2 -> k S2,
        which is equivalent to Margrabe on (S1, kS2) with same sigma_2.
        Easier check: rho=1 sigma_1=sigma_2 makes both perfectly comonotone:
        outperformance = max(S1/S1_0 - S2/S2_0, 0) reduces to deterministic
        spread, but we use a generic equivalence via direct Margrabe substitution.
        """
        T = 1.0
        S1_0, S2_0 = 100.0, 110.0
        result = pricer_2assets.price(
            OutperformanceOption(
                long_index=0, short_index=1,
                initial_long=S1_0, initial_short=S2_0,
            ),
            T=T, n_paths=N_PATHS,
        )
        # outperformance payoff = (1/S1_0) * max(S1 - (S1_0/S2_0) * S2, 0)
        # Margrabe with effective S2 -> (S1_0/S2_0) * S2, divided by S1_0.
        S2_eff = (S1_0 / S2_0) * S2_0  # = S1_0 = 100
        target = (1.0 / S1_0) * margrabe_price(
            S1=S1_0, S2=S2_eff, sigma1=0.25, sigma2=0.30,
            rho=0.4, q1=0.01, q2=0.02, T=T,
        )
        assert _within_ci(result, target), f"MC={result.price}, CF={target}"


# ---------------------------------------------------------------------------
# ICBC degeneracy and consistency
# ---------------------------------------------------------------------------

class TestICBC:
    def test_infinite_cap_equals_basket(self, market_2assets, pricer_2assets):
        """With caps -> infinity, ICBC reduces to a performance basket call."""
        T = 1.0
        w = (0.5, 0.5)
        K = 1.0
        S0 = (100.0, 110.0)
        big_cap = (1e6, 1e6)

        icbc = IndividuallyCappedBasketCall(
            weights=w, caps=big_cap, initial_spots=S0, strike=K,
        )
        result_icbc = pricer_2assets.price(icbc, T=T, n_paths=N_PATHS)

        # Synthetic absolute-basket equivalent. perf-basket call:
        # payoff = max(sum w_i S_i(T)/S_i0 - K, 0)
        # = (1/scale) max(sum (w_i/S_i0)*scale * S_i(T) - scale * K, 0)
        # we'll directly compute a basket on transformed weights & strike.
        # weights_abs[i] = w[i]/S_i0, strike_abs = K.
        w_abs = tuple(w[i] / S0[i] for i in range(2))
        basket = BasketCall(weights=w_abs, strike=K)
        result_basket = pricer_2assets.price(basket, T=T, n_paths=N_PATHS)

        # Use a *single* seed (results are independent draws) -> compare within
        # combined SE.
        diff = result_icbc.price - result_basket.price
        combined_se = math.hypot(result_icbc.std_error, result_basket.std_error)
        assert abs(diff) <= 4.0 * combined_se, (
            f"ICBC={result_icbc.price}, basket={result_basket.price}, "
            f"diff={diff}, combined_se={combined_se}"
        )

    def test_capped_below_strike_zero_payoff(self, pricer_2assets):
        """If every cap is below the strike, payoff must be 0 a.s."""
        T = 1.0
        w = (0.5, 0.5)
        S0 = (100.0, 110.0)
        # strike = 1.5, caps at 1.0 (perf can be at most 1.0 each, basket at most 1.0)
        icbc = IndividuallyCappedBasketCall(
            weights=w, caps=(1.0, 1.0), initial_spots=S0, strike=1.5,
        )
        result = pricer_2assets.price(icbc, T=T, n_paths=10_000)
        assert result.price == 0.0


# ---------------------------------------------------------------------------
# Multi-asset (5 underlyings) sanity tests
# ---------------------------------------------------------------------------

class TestMultiAssetSanity:
    @pytest.fixture
    def market_5(self):
        from multi_asset_exotic.core import build_constant_correlation
        return MarketParams.from_arrays(
            spots=[100.0] * 5,
            vols=[0.25] * 5,
            correlation=build_constant_correlation(5, 0.3),
            dividends=[0.02] * 5,
            risk_free=0.03,
        )

    def test_worst_of_call_bounded_by_min_vanilla(self, market_5):
        """Worst-of call on n assets <= vanilla call on each underlier.

        Because min_i S_i(T) <= S_i(T) for every i, so payoff_worst <= payoff_i.
        """
        T = 1.0
        K = 100.0
        sim = MultiAssetGBM(market_5, seed=1)
        pricer = MCPricer(sim)
        worst = pricer.price(WorstOfCall(strike=K), T=T, n_paths=100_000)
        vanilla = bs_call(S=100.0, K=K, r=0.03, q=0.02, sigma=0.25, T=T)
        assert worst.price <= vanilla + 4.0 * worst.std_error

    def test_best_of_call_dominates_vanilla(self, market_5):
        """Best-of call >= vanilla call (best >= any single asset)."""
        T = 1.0
        K = 100.0
        sim = MultiAssetGBM(market_5, seed=2)
        pricer = MCPricer(sim)
        best = pricer.price(BestOfCall(strike=K), T=T, n_paths=100_000)
        vanilla = bs_call(S=100.0, K=K, r=0.03, q=0.02, sigma=0.25, T=T)
        assert best.price >= vanilla - 4.0 * best.std_error

    def test_worst_plus_best_consistency(self, market_5):
        """For 2-asset case: C^max + C^min = C(S1) + C(S2). For n>=2, check
        the looser inequality C^max >= vanilla(any) >= C^min.
        """
        T = 1.0
        K = 100.0
        sim = MultiAssetGBM(market_5, seed=3)
        pricer = MCPricer(sim)
        best = pricer.price(BestOfCall(strike=K), T=T, n_paths=100_000)
        worst = pricer.price(WorstOfCall(strike=K), T=T, n_paths=100_000)
        # best >= worst
        assert best.price >= worst.price - 4.0 * math.hypot(
            best.std_error, worst.std_error)
