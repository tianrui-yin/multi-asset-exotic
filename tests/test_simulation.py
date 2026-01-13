"""Tests for the multi-asset GBM simulator."""

from __future__ import annotations

import numpy as np
import pytest

from multi_asset_exotic.core import MarketParams, MultiAssetGBM


class TestMarketParamsValidation:
    def test_empty_assets_raises(self):
        with pytest.raises(ValueError):
            MarketParams.from_arrays(spots=[], vols=[], correlation=np.zeros((0, 0)))

    def test_mismatched_correlation_raises(self):
        with pytest.raises(ValueError):
            MarketParams.from_arrays(
                spots=[100.0, 100.0],
                vols=[0.2, 0.2],
                correlation=np.eye(3),
            )

    def test_non_symmetric_correlation_raises(self):
        bad = np.array([[1.0, 0.5], [0.3, 1.0]])
        with pytest.raises(ValueError):
            MarketParams.from_arrays(spots=[100.0, 100.0], vols=[0.2, 0.2],
                                     correlation=bad)

    def test_non_unit_diagonal_raises(self):
        bad = np.array([[1.0, 0.5], [0.5, 0.95]])
        with pytest.raises(ValueError):
            MarketParams.from_arrays(spots=[100.0, 100.0], vols=[0.2, 0.2],
                                     correlation=bad)

    def test_negative_spot_raises(self):
        with pytest.raises(ValueError):
            MarketParams.from_arrays(spots=[-1.0, 100.0], vols=[0.2, 0.2],
                                     correlation=np.eye(2))


class TestTerminalSimulation:
    def test_shape(self, toy_market_5assets: MarketParams):
        sim = MultiAssetGBM(toy_market_5assets, seed=0)
        S = sim.simulate_terminal(T=1.0, n_paths=1000, antithetic=False)
        assert S.shape == (1000, 5)

    def test_antithetic_requires_even(self, toy_market_5assets: MarketParams):
        sim = MultiAssetGBM(toy_market_5assets, seed=0)
        with pytest.raises(ValueError):
            sim.simulate_terminal(T=1.0, n_paths=999, antithetic=True)

    def test_mean_under_zero_rate(self):
        """E[S_T] = S_0 * exp((r - q) T). With r=q=0, mean = S_0."""
        mkt = MarketParams.from_arrays(
            spots=[100.0, 100.0],
            vols=[0.2, 0.3],
            correlation=np.array([[1.0, 0.4], [0.4, 1.0]]),
            dividends=[0.0, 0.0],
            risk_free=0.0,
        )
        sim = MultiAssetGBM(mkt, seed=42)
        S = sim.simulate_terminal(T=1.0, n_paths=200_000, antithetic=True)
        np.testing.assert_allclose(S.mean(axis=0), [100.0, 100.0], rtol=5e-3)

    def test_forward_with_rate_and_dividend(self):
        """E[S_T] = S_0 * exp((r - q) T) under Q."""
        r, q = 0.05, 0.02
        T = 2.0
        mkt = MarketParams.from_arrays(
            spots=[100.0, 100.0],
            vols=[0.2, 0.2],
            correlation=np.eye(2),
            dividends=[q, q],
            risk_free=r,
        )
        sim = MultiAssetGBM(mkt, seed=1)
        S = sim.simulate_terminal(T=T, n_paths=200_000, antithetic=True)
        expected = 100.0 * np.exp((r - q) * T)
        np.testing.assert_allclose(S.mean(axis=0), [expected, expected], rtol=5e-3)

    def test_lognormal_variance(self):
        """Var[log S_T] = sigma^2 * T."""
        mkt = MarketParams.from_arrays(
            spots=[100.0], vols=[0.25], correlation=np.eye(1), risk_free=0.0,
        )
        sim = MultiAssetGBM(mkt, seed=7)
        S = sim.simulate_terminal(T=1.5, n_paths=300_000, antithetic=True)
        var_log = np.var(np.log(S[:, 0]))
        np.testing.assert_allclose(var_log, 0.25 ** 2 * 1.5, rtol=2e-2)

    def test_correlation_recovered(self):
        """Empirical correlation of log returns matches input rho."""
        rho_in = 0.7
        mkt = MarketParams.from_arrays(
            spots=[100.0, 100.0],
            vols=[0.2, 0.2],
            correlation=np.array([[1.0, rho_in], [rho_in, 1.0]]),
            risk_free=0.0,
        )
        sim = MultiAssetGBM(mkt, seed=11)
        S = sim.simulate_terminal(T=1.0, n_paths=200_000, antithetic=True)
        log_R = np.log(S / mkt.spots)
        emp_corr = np.corrcoef(log_R.T)[0, 1]
        np.testing.assert_allclose(emp_corr, rho_in, atol=5e-3)


class TestPathSimulation:
    def test_shape(self, toy_market_5assets: MarketParams):
        sim = MultiAssetGBM(toy_market_5assets, seed=0)
        paths = sim.simulate_paths(T=1.0, n_steps=12, n_paths=1000, antithetic=False)
        assert paths.shape == (1000, 13, 5)

    def test_starts_at_spot(self, toy_market_5assets: MarketParams):
        sim = MultiAssetGBM(toy_market_5assets, seed=0)
        paths = sim.simulate_paths(T=1.0, n_steps=12, n_paths=100, antithetic=False)
        expected = np.broadcast_to(toy_market_5assets.spots, paths[:, 0, :].shape)
        np.testing.assert_allclose(paths[:, 0, :], expected)

    def test_terminal_matches_distribution(self):
        """One-step path simulation has the same terminal law as direct terminal."""
        mkt = MarketParams.from_arrays(
            spots=[100.0, 100.0],
            vols=[0.2, 0.25],
            correlation=np.array([[1.0, 0.5], [0.5, 1.0]]),
            risk_free=0.03, dividends=[0.01, 0.01],
        )
        sim1 = MultiAssetGBM(mkt, seed=2024)
        S1 = sim1.simulate_terminal(T=1.0, n_paths=100_000, antithetic=True)
        sim2 = MultiAssetGBM(mkt, seed=2025)
        paths = sim2.simulate_paths(T=1.0, n_steps=1, n_paths=100_000, antithetic=True)
        S2 = paths[:, -1, :]
        # means and stds should agree (independent seeds, large N)
        np.testing.assert_allclose(S1.mean(axis=0), S2.mean(axis=0), rtol=1e-2)
        np.testing.assert_allclose(S1.std(axis=0), S2.std(axis=0), rtol=2e-2)
