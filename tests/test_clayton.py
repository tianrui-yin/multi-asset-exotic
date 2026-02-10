"""Tests for ClaytonCopula: marginal uniformity, asymmetric tail dependence,
and pricing impact vs Gaussian/Student-t on multi-asset payoffs.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from multi_asset_exotic.copula import (
    ClaytonCopula,
    GaussianCopula,
    StudentTCopula,
)
from multi_asset_exotic.core import (
    MarketParams,
    build_constant_correlation,
    simulate_terminal_with_copula,
)


class TestClaytonValidation:
    def test_invalid_dim_raises(self):
        with pytest.raises(ValueError, match="dim must be >= 2"):
            ClaytonCopula(dim=1, theta=2.0)

    def test_nonpositive_theta_raises(self):
        with pytest.raises(ValueError, match="theta must be positive"):
            ClaytonCopula(dim=3, theta=0.0)
        with pytest.raises(ValueError, match="theta must be positive"):
            ClaytonCopula(dim=3, theta=-1.0)

    def test_repr_contains_lambda_lower(self):
        cop = ClaytonCopula(dim=3, theta=2.0)
        text = repr(cop)
        assert "theta" in text
        assert "lambda_L" in text
        assert "dim=3" in text


class TestClaytonMarginalUniformity:
    def test_uniform_marginals_theta_small(self):
        cop = ClaytonCopula(dim=3, theta=0.5)
        rng = np.random.default_rng(0)
        U = cop.sample(200_000, rng)
        assert U.shape == (200_000, 3)
        np.testing.assert_allclose(U.mean(axis=0), 0.5, atol=5e-3)
        np.testing.assert_allclose(U.var(axis=0), 1.0 / 12.0, atol=5e-3)

    def test_uniform_marginals_theta_large(self):
        cop = ClaytonCopula(dim=4, theta=5.0)
        rng = np.random.default_rng(1)
        U = cop.sample(200_000, rng)
        np.testing.assert_allclose(U.mean(axis=0), 0.5, atol=5e-3)
        np.testing.assert_allclose(U.var(axis=0), 1.0 / 12.0, atol=5e-3)

    def test_samples_in_unit_hypercube(self):
        cop = ClaytonCopula(dim=2, theta=2.0)
        rng = np.random.default_rng(2)
        U = cop.sample(10_000, rng)
        assert (U > 0.0).all() and (U < 1.0).all()

    def test_n_paths_invalid_raises(self):
        cop = ClaytonCopula(dim=2, theta=1.0)
        with pytest.raises(ValueError, match="n_paths must be positive"):
            cop.sample(0, np.random.default_rng(0))


class TestClaytonTailDependence:
    def test_tail_dependence_formula(self):
        """lambda_L = 2^{-1/theta}; lambda_U = 0."""
        for theta in [0.5, 1.0, 2.0, 5.0]:
            cop = ClaytonCopula(dim=2, theta=theta)
            assert cop.tail_dependence_lower() == pytest.approx(2.0 ** (-1.0 / theta))
            assert cop.tail_dependence_upper() == 0.0

    def test_tail_dependence_monotone_in_theta(self):
        """Higher theta -> stronger lower tail dependence (monotone in theta)."""
        lams = [ClaytonCopula(dim=2, theta=t).tail_dependence_lower()
                for t in [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]]
        assert all(lams[i] < lams[i + 1] for i in range(len(lams) - 1))
        assert lams[-1] < 1.0  # bounded above by 1
        assert lams[0] > 0.0

    def test_empirical_lower_tail_dependence(self):
        """Empirically estimate P(U2 <= u | U1 <= u) at small u; should
        converge to lambda_L = 2^{-1/theta}."""
        theta = 2.0
        cop = ClaytonCopula(dim=2, theta=theta)
        rng = np.random.default_rng(42)
        U = cop.sample(500_000, rng)
        u = 0.01
        cond = (U[:, 0] <= u) & (U[:, 1] <= u)
        marg = (U[:, 0] <= u)
        emp = cond.sum() / max(marg.sum(), 1)
        theo = 2.0 ** (-1.0 / theta)
        np.testing.assert_allclose(emp, theo, rtol=0.15)

    def test_empirical_upper_tail_independence(self):
        """Clayton has lambda_U = 0: at small (1-u), conditional should go to 0."""
        theta = 2.0
        cop = ClaytonCopula(dim=2, theta=theta)
        rng = np.random.default_rng(7)
        U = cop.sample(500_000, rng)
        u_high = 0.99
        cond = (U[:, 0] >= u_high) & (U[:, 1] >= u_high)
        marg = (U[:, 0] >= u_high)
        emp = cond.sum() / max(marg.sum(), 1)
        # asymptotic lambda_U = 0; empirical at u_high=0.99 should be small
        assert emp < 0.1

    def test_kendall_tau_formula(self):
        """tau = theta / (theta + 2)."""
        for theta in [0.5, 1.0, 2.0, 5.0]:
            cop = ClaytonCopula(dim=2, theta=theta)
            assert cop.kendall_tau() == pytest.approx(theta / (theta + 2.0))


class TestClaytonAsymmetryVsStudentT:
    """Clayton lower-only vs Student-t symmetric: distinguishable on directional
    payoffs."""

    @staticmethod
    def _price_payoff(market, copula, T, n_paths, seed, payoff_fn):
        S = simulate_terminal_with_copula(market, copula, T, n_paths, seed=seed)
        pv = math.exp(-market.risk_free * T) * payoff_fn(S)
        return float(pv.mean()), float(pv.std(ddof=1) / math.sqrt(n_paths))

    def _market(self, n=5):
        return MarketParams.from_arrays(
            spots=[100.0] * n,
            vols=[0.25] * n,
            correlation=build_constant_correlation(n, 0.3),
            dividends=[0.02] * n,
            risk_free=0.03,
        )

    def test_best_of_put_otm_clayton_above_gaussian(self):
        """BestOfPut(K=80): payoff if every asset < 80 -> lower tail dep helps.
        Clayton (lambda_L ~ 0.7) >> Gaussian (lambda_L = 0)."""
        mkt = self._market()
        T, n_paths = 2.0, 200_000

        def payoff(S: np.ndarray) -> np.ndarray:
            return np.maximum(80.0 - S.max(axis=1), 0.0)

        gauss = GaussianCopula(mkt.correlation)
        clayton = ClaytonCopula(dim=5, theta=2.0)  # lambda_L = 0.707
        p_g, se_g = self._price_payoff(mkt, gauss, T, n_paths, 2025, payoff)
        p_c, se_c = self._price_payoff(mkt, clayton, T, n_paths, 2025, payoff)

        combined_se = math.hypot(se_g, se_c)
        assert p_c - p_g > 4.0 * combined_se, (
            f"Clayton BestOfPut(K=80) {p_c} should exceed Gaussian {p_g} "
            f"by more than 4 SE ({combined_se})"
        )

    def test_worst_of_call_otm_clayton_below_student_t(self):
        """WorstOfCall(K=130): needs all assets > 130 -> upper tail dep matters.
        Clayton has lambda_U = 0; Student-t has positive lambda_U.
        Hence price(Clayton) < price(Student-t) for this OTM call."""
        mkt = self._market()
        T, n_paths = 2.0, 200_000

        def payoff(S: np.ndarray) -> np.ndarray:
            return np.maximum(S.min(axis=1) - 130.0, 0.0)

        clayton = ClaytonCopula(dim=5, theta=2.0)
        t_cop = StudentTCopula(mkt.correlation, nu=4.0)
        p_c, se_c = self._price_payoff(mkt, clayton, T, n_paths, 2025, payoff)
        p_t, se_t = self._price_payoff(mkt, t_cop, T, n_paths, 2025, payoff)

        combined_se = math.hypot(se_c, se_t)
        assert p_t - p_c > 4.0 * combined_se, (
            f"Student-t WorstOfCall(K=130) {p_t} should exceed Clayton {p_c} "
            f"by more than 4 SE ({combined_se}); Clayton has no upper tail."
        )

    def test_zero_correlation_recovered_loosely(self):
        """Small theta -> Clayton approaches independence. Sanity: empirical
        Spearman rho should be small for theta -> 0."""
        cop = ClaytonCopula(dim=2, theta=0.05)
        rng = np.random.default_rng(11)
        U = cop.sample(100_000, rng)
        rho_spearman = np.corrcoef(U.T)[0, 1]
        assert abs(rho_spearman) < 0.05
