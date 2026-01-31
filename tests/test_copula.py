"""Copula tests: marginal uniformity, tail dependence, t-copula amplifies tail risk."""

from __future__ import annotations

import math

import numpy as np

from multi_asset_exotic.copula import GaussianCopula, StudentTCopula
from multi_asset_exotic.core import (
    MarketParams,
    build_constant_correlation,
    simulate_terminal_with_copula,
)


class TestMarginalUniformity:
    def test_gaussian_copula_uniform_marginals(self):
        corr = build_constant_correlation(3, 0.5)
        cop = GaussianCopula(corr)
        rng = np.random.default_rng(0)
        U = cop.sample(200_000, rng)
        # each column ~ Uniform(0, 1) -> mean ~ 0.5, var ~ 1/12
        np.testing.assert_allclose(U.mean(axis=0), 0.5, atol=5e-3)
        np.testing.assert_allclose(U.var(axis=0), 1.0 / 12.0, atol=5e-3)

    def test_t_copula_uniform_marginals(self):
        corr = build_constant_correlation(3, 0.5)
        cop = StudentTCopula(corr, nu=5.0)
        rng = np.random.default_rng(1)
        U = cop.sample(200_000, rng)
        np.testing.assert_allclose(U.mean(axis=0), 0.5, atol=5e-3)
        np.testing.assert_allclose(U.var(axis=0), 1.0 / 12.0, atol=5e-3)


class TestTailDependence:
    def test_gaussian_zero_tail_dependence(self):
        cop = GaussianCopula(build_constant_correlation(2, 0.5))
        assert cop.tail_dependence_lower() == 0.0
        assert cop.tail_dependence_upper() == 0.0

    def test_t_tail_dependence_decreases_with_nu(self):
        """As nu -> infinity, t-copula converges to Gaussian (lambda -> 0)."""
        corr = build_constant_correlation(2, 0.5)
        lam_low_nu = StudentTCopula(corr, nu=3).tail_dependence_lower()
        lam_med_nu = StudentTCopula(corr, nu=20).tail_dependence_lower()
        lam_high_nu = StudentTCopula(corr, nu=200).tail_dependence_lower()
        assert lam_low_nu > lam_med_nu > lam_high_nu
        assert lam_low_nu > 0.1     # tangible positive value at nu=3
        assert lam_high_nu < 0.01   # nearly Gaussian

    def test_t_empirical_tail_dependence(self):
        """Empirically estimate lower tail dependence and compare to formula."""
        rho = 0.5
        nu = 5.0
        corr = np.array([[1.0, rho], [rho, 1.0]])
        cop = StudentTCopula(corr, nu=nu)
        rng = np.random.default_rng(42)
        U = cop.sample(500_000, rng)
        # lambda_L ~ P(U2 <= u | U1 <= u) for small u
        u = 0.01
        cond = (U[:, 0] <= u) & (U[:, 1] <= u)
        marg = (U[:, 0] <= u)
        emp = cond.sum() / max(marg.sum(), 1)
        theo = cop.tail_dependence_lower()
        # 50% relative tolerance: small-sample noise at quantile 1%
        np.testing.assert_allclose(emp, theo, rtol=0.4)


class TestGaussianVsT:
    """t-copula vs Gaussian on extreme joint events.

    The t-copula has positive tail dependence: when one asset hits an extreme,
    others are conditionally more likely to follow. We benchmark this on:
    - WorstOfCall OTM (requires every asset to rally jointly): t-copula > Gaussian.
    - BestOfPut OTM (requires every asset to drop jointly): t-copula > Gaussian.
    """

    @staticmethod
    def _price_terminal_payoff(market, copula, T, n_paths, seed, payoff_fn):
        S = simulate_terminal_with_copula(market, copula, T, n_paths, seed=seed)
        pv = math.exp(-market.risk_free * T) * payoff_fn(S)
        return pv.mean(), pv.std(ddof=1) / math.sqrt(n_paths)

    def _market(self, n=5, rho=0.3, vol=0.25, r=0.03, q=0.02):
        return MarketParams.from_arrays(
            spots=[100.0] * n,
            vols=[vol] * n,
            correlation=build_constant_correlation(n, rho),
            dividends=[q] * n,
            risk_free=r,
        )

    def test_t_copula_increases_worst_of_call_otm(self):
        """WorstOfCall(K=130): requires all assets > 130 -> tail dependence helps."""
        mkt = self._market()
        T, n_paths = 2.0, 200_000

        def payoff(S: np.ndarray) -> np.ndarray:
            return np.maximum(S.min(axis=1) - 130.0, 0.0)

        gauss = GaussianCopula(mkt.correlation)
        p_g, se_g = self._price_terminal_payoff(mkt, gauss, T, n_paths, 2025, payoff)
        t_cop = StudentTCopula(mkt.correlation, nu=4.0)
        p_t, se_t = self._price_terminal_payoff(mkt, t_cop, T, n_paths, 2025, payoff)

        combined_se = math.hypot(se_g, se_t)
        assert p_t - p_g > 4.0 * combined_se, (
            f"t-copula WorstOfCall(K=130) {p_t} should exceed Gaussian {p_g} "
            f"by more than 4 combined SE ({combined_se})"
        )

    def test_t_copula_increases_best_of_put_otm(self):
        """BestOfPut(K=80): payoff if every asset is below 80 -> collective downside."""
        mkt = self._market()
        T, n_paths = 2.0, 200_000

        def payoff(S: np.ndarray) -> np.ndarray:
            return np.maximum(80.0 - S.max(axis=1), 0.0)

        gauss = GaussianCopula(mkt.correlation)
        p_g, se_g = self._price_terminal_payoff(mkt, gauss, T, n_paths, 2025, payoff)
        t_cop = StudentTCopula(mkt.correlation, nu=4.0)
        p_t, se_t = self._price_terminal_payoff(mkt, t_cop, T, n_paths, 2025, payoff)

        combined_se = math.hypot(se_g, se_t)
        assert p_t - p_g > 4.0 * combined_se, (
            f"t-copula BestOfPut(K=80) {p_t} should exceed Gaussian {p_g} "
            f"by more than 4 combined SE ({combined_se})"
        )

    def test_gaussian_copula_matches_GBM(self):
        """Gaussian copula on GBM marginals must match the direct multi-asset GBM."""
        from multi_asset_exotic.core import MultiAssetGBM

        n = 3
        rho = 0.4
        corr = build_constant_correlation(n, rho)
        market = MarketParams.from_arrays(
            spots=[100.0] * n,
            vols=[0.2] * n,
            correlation=corr,
            dividends=[0.02] * n,
            risk_free=0.03,
        )
        T = 1.0
        n_paths = 100_000

        S_copula = simulate_terminal_with_copula(
            market, GaussianCopula(corr), T, n_paths, seed=99,
        )
        sim = MultiAssetGBM(market, seed=99)
        S_direct = sim.simulate_terminal(T, n_paths, antithetic=False)

        # match means and stds within MC noise
        np.testing.assert_allclose(S_copula.mean(axis=0), S_direct.mean(axis=0),
                                   rtol=2e-2)
        np.testing.assert_allclose(S_copula.std(axis=0), S_direct.std(axis=0),
                                   rtol=3e-2)
