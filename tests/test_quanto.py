"""Quanto MC tests vs closed-form benchmark."""

from __future__ import annotations

import math

import numpy as np
import pytest

from multi_asset_exotic.core import MultiAssetGBM
from multi_asset_exotic.pricers import MCPricer, quanto_call, quanto_put
from multi_asset_exotic.products import (
    QuantoCall,
    QuantoPut,
    build_quanto_market,
)


N_PATHS = 200_000


@pytest.fixture
def quanto_params():
    return dict(
        S0=100.0, X0=1.10,
        sigma_S=0.22, sigma_X=0.10,
        rho_SX=0.3,
        r_d=0.04, r_f=0.02, q=0.01,
        K=100.0, T=1.0,
        notional_fx=1.0,
    )


class TestQuantoMC:
    def test_call_vs_closed_form(self, quanto_params):
        p = quanto_params
        mkt = build_quanto_market(
            S0=p["S0"], X0=p["X0"],
            sigma_S=p["sigma_S"], sigma_X=p["sigma_X"], rho_SX=p["rho_SX"],
            r_d=p["r_d"], r_f=p["r_f"], q=p["q"],
        )
        sim = MultiAssetGBM(mkt, seed=42)
        pricer = MCPricer(sim)
        result = pricer.price(
            QuantoCall(strike=p["K"], notional_fx=p["notional_fx"]),
            T=p["T"], n_paths=N_PATHS,
        )
        cf = quanto_call(
            S=p["S0"], K=p["K"], r_d=p["r_d"], r_f=p["r_f"], q=p["q"],
            sigma_S=p["sigma_S"], sigma_X=p["sigma_X"], rho_SX=p["rho_SX"],
            T=p["T"], notional_fx=p["notional_fx"],
        )
        assert abs(result.price - cf) <= 4.0 * result.std_error, (
            f"MC={result.price}, CF={cf}, SE={result.std_error}"
        )

    def test_put_vs_closed_form(self, quanto_params):
        p = quanto_params
        mkt = build_quanto_market(
            S0=p["S0"], X0=p["X0"],
            sigma_S=p["sigma_S"], sigma_X=p["sigma_X"], rho_SX=p["rho_SX"],
            r_d=p["r_d"], r_f=p["r_f"], q=p["q"],
        )
        sim = MultiAssetGBM(mkt, seed=43)
        pricer = MCPricer(sim)
        result = pricer.price(
            QuantoPut(strike=p["K"]),
            T=p["T"], n_paths=N_PATHS,
        )
        cf = quanto_put(
            S=p["S0"], K=p["K"], r_d=p["r_d"], r_f=p["r_f"], q=p["q"],
            sigma_S=p["sigma_S"], sigma_X=p["sigma_X"], rho_SX=p["rho_SX"],
            T=p["T"],
        )
        assert abs(result.price - cf) <= 4.0 * result.std_error, (
            f"MC={result.price}, CF={cf}, SE={result.std_error}"
        )

    def test_correlation_effect_on_call(self, quanto_params):
        """Higher rho_SX -> lower quanto call (drift adjustment is negative)."""
        p = quanto_params
        prices = []
        for rho in [-0.6, 0.0, 0.6]:
            mkt = build_quanto_market(
                S0=p["S0"], X0=p["X0"],
                sigma_S=p["sigma_S"], sigma_X=p["sigma_X"], rho_SX=rho,
                r_d=p["r_d"], r_f=p["r_f"], q=p["q"],
            )
            sim = MultiAssetGBM(mkt, seed=2026)
            pricer = MCPricer(sim)
            result = pricer.price(QuantoCall(strike=p["K"]), T=p["T"], n_paths=100_000)
            prices.append(result.price)
        # monotone strictly decreasing in rho
        assert prices[0] > prices[1] > prices[2]


class TestQuantoMarketSanity:
    """Ensure build_quanto_market actually produces the right E[S(T)]."""

    def test_expected_S_under_quanto_drift(self, quanto_params):
        p = quanto_params
        mkt = build_quanto_market(
            S0=p["S0"], X0=p["X0"],
            sigma_S=p["sigma_S"], sigma_X=p["sigma_X"], rho_SX=p["rho_SX"],
            r_d=p["r_d"], r_f=p["r_f"], q=p["q"],
        )
        sim = MultiAssetGBM(mkt, seed=99)
        S = sim.simulate_terminal(T=p["T"], n_paths=300_000, antithetic=True)
        b_quanto = p["r_f"] - p["q"] - p["rho_SX"] * p["sigma_S"] * p["sigma_X"]
        expected_S = p["S0"] * math.exp(b_quanto * p["T"])
        # FX forward: E[X(T)] = X0 exp((r_d - r_f) T)
        expected_X = p["X0"] * math.exp((p["r_d"] - p["r_f"]) * p["T"])
        np.testing.assert_allclose(S[:, 0].mean(), expected_S, rtol=5e-3)
        np.testing.assert_allclose(S[:, 1].mean(), expected_X, rtol=5e-3)
