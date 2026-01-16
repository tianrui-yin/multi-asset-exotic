"""Tests for closed-form pricers: BS, Margrabe, Stulz, Quanto.

Stulz formulas are independently validated against 2D numerical integration
of the bivariate lognormal density.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import dblquad

from multi_asset_exotic.pricers.closed_form import (
    bs_call,
    bs_put,
    margrabe_price,
    quanto_call,
    quanto_put,
    stulz_call_max,
    stulz_call_min,
    stulz_put_max,
    stulz_put_min,
)


# ---------------------------------------------------------------------------
# Numerical bivariate lognormal expectation, used as ground-truth benchmark
# ---------------------------------------------------------------------------

def _bivariate_lognormal_expectation(
    payoff,
    S1, S2, sigma1, sigma2, rho,
    q1, q2, r, T,
    z_max: float = 8.0,
) -> float:
    """Compute e^{-rT} E^Q[payoff(S1_T, S2_T)] by 2D numerical integration.

    Uses standard normal integration variables (z1, z2) with the Cholesky
    transformation Z2 = rho z1 + sqrt(1 - rho^2) w to inject the correlation.
    """
    mu1 = math.log(S1) + (r - q1 - 0.5 * sigma1 ** 2) * T
    mu2 = math.log(S2) + (r - q2 - 0.5 * sigma2 ** 2) * T
    s1 = sigma1 * math.sqrt(T)
    s2 = sigma2 * math.sqrt(T)
    sqrt_1mr2 = math.sqrt(max(1.0 - rho ** 2, 0.0))

    def integrand(w, z1):
        z2 = rho * z1 + sqrt_1mr2 * w
        S1T = math.exp(mu1 + s1 * z1)
        S2T = math.exp(mu2 + s2 * z2)
        density = (1.0 / (2.0 * math.pi)) * math.exp(-0.5 * (z1 ** 2 + w ** 2))
        return payoff(S1T, S2T) * density

    result = dblquad(integrand,
                     -z_max, z_max,
                     lambda _: -z_max, lambda _: z_max,
                     epsabs=1e-6, epsrel=1e-6)
    val = result[0]
    return math.exp(-r * T) * val


# ---------------------------------------------------------------------------
# Black-Scholes vanilla
# ---------------------------------------------------------------------------

class TestBlackScholes:
    def test_call_atm_known_value(self):
        # S=100, K=100, r=0.05, q=0, sigma=0.2, T=1: classic value ~10.45
        price = bs_call(S=100.0, K=100.0, r=0.05, q=0.0, sigma=0.2, T=1.0)
        np.testing.assert_allclose(price, 10.45058, atol=1e-4)

    def test_put_call_parity(self):
        S, K, r, q, sigma, T = 110.0, 100.0, 0.04, 0.02, 0.25, 0.75
        c = bs_call(S, K, r, q, sigma, T)
        p = bs_put(S, K, r, q, sigma, T)
        lhs = c - p
        rhs = S * math.exp(-q * T) - K * math.exp(-r * T)
        np.testing.assert_allclose(lhs, rhs, atol=1e-10)

    def test_zero_vol_intrinsic(self):
        # zero vol limit: call = max(F - K, 0) * df
        S, K, r, q, T = 100.0, 80.0, 0.05, 0.0, 1.0
        c = bs_call(S, K, r, q, 1e-12, T)
        expected = math.exp(-r * T) * max(S * math.exp((r - q) * T) - K, 0.0)
        np.testing.assert_allclose(c, expected, atol=1e-6)


# ---------------------------------------------------------------------------
# Margrabe (1978)
# ---------------------------------------------------------------------------

class TestMargrabe:
    def test_reduces_to_call_when_S2_constant(self):
        """If sigma_2 = 0 and S_2(0) = K e^{(q2-r)T}, then S_2(T) = K and Margrabe
        equals a vanilla BS call on S_1 with strike K."""
        S1, sigma1, q1, T, r = 100.0, 0.2, 0.0, 1.0, 0.05
        K = 100.0
        q2 = 0.0
        S2 = K * math.exp((q2 - r) * T)  # ensures S2(T) = K under zero vol
        v = margrabe_price(S1, S2, sigma1, 1e-8, 0.0, q1, q2, T)
        expected = bs_call(S1, K, r, q1, sigma1, T)
        np.testing.assert_allclose(v, expected, atol=1e-3)

    def test_numerical_integration(self):
        S1, S2 = 100.0, 110.0
        sigma1, sigma2 = 0.25, 0.30
        rho = 0.4
        q1, q2 = 0.01, 0.02
        r, T = 0.03, 1.0
        cf = margrabe_price(S1, S2, sigma1, sigma2, rho, q1, q2, T)
        num = _bivariate_lognormal_expectation(
            lambda s1, s2: max(s1 - s2, 0.0),
            S1, S2, sigma1, sigma2, rho, q1, q2, r, T,
        )
        np.testing.assert_allclose(cf, num, rtol=2e-3)

    def test_zero_correlation(self):
        S1, S2 = 100.0, 100.0
        sigma1, sigma2 = 0.25, 0.25
        cf = margrabe_price(S1, S2, sigma1, sigma2, 0.0, 0.0, 0.0, 1.0)
        num = _bivariate_lognormal_expectation(
            lambda s1, s2: max(s1 - s2, 0.0),
            S1, S2, sigma1, sigma2, 0.0, 0.0, 0.0, 0.0, 1.0,
        )
        np.testing.assert_allclose(cf, num, rtol=2e-3)


# ---------------------------------------------------------------------------
# Stulz (1982) on min/max
# ---------------------------------------------------------------------------

class TestStulz:
    @pytest.fixture
    def params(self):
        return dict(
            S1=100.0, S2=110.0,
            sigma1=0.25, sigma2=0.30,
            rho=0.4,
            q1=0.01, q2=0.02,
            r=0.03, K=105.0, T=1.0,
        )

    def test_call_max_vs_numerical(self, params):
        cf = stulz_call_max(**params)
        num = _bivariate_lognormal_expectation(
            lambda s1, s2: max(max(s1, s2) - params["K"], 0.0),
            params["S1"], params["S2"], params["sigma1"], params["sigma2"],
            params["rho"], params["q1"], params["q2"], params["r"], params["T"],
        )
        np.testing.assert_allclose(cf, num, rtol=2e-3)

    def test_call_min_vs_numerical(self, params):
        cf = stulz_call_min(**params)
        num = _bivariate_lognormal_expectation(
            lambda s1, s2: max(min(s1, s2) - params["K"], 0.0),
            params["S1"], params["S2"], params["sigma1"], params["sigma2"],
            params["rho"], params["q1"], params["q2"], params["r"], params["T"],
        )
        np.testing.assert_allclose(cf, num, rtol=3e-3)

    def test_identity_max_plus_min(self, params):
        """C^max(K) + C^min(K) = BS(S1, K) + BS(S2, K)."""
        cmax = stulz_call_max(**params)
        cmin = stulz_call_min(**params)
        c1 = bs_call(params["S1"], params["K"], params["r"], params["q1"],
                     params["sigma1"], params["T"])
        c2 = bs_call(params["S2"], params["K"], params["r"], params["q2"],
                     params["sigma2"], params["T"])
        np.testing.assert_allclose(cmax + cmin, c1 + c2, atol=1e-10)

    def test_perfectly_correlated_same_vol(self):
        """rho=1 and sigma1=sigma2: max and min are deterministic functions of one
        asset. With S1 < S2 and same vol, max = S2 always (in level terms... not
        quite, because absolute levels differ). Easier: check ordering preserved.
        """
        # With S1 == S2, sigma1 == sigma2, rho = 1, then S1(T) = S2(T) almost surely.
        # max = min = S1(T), so C^max = C^min = BS call.
        S = 100.0
        sigma = 0.25
        q = 0.02
        r, K, T = 0.03, 100.0, 1.0
        cmax = stulz_call_max(S, S, sigma, sigma, 0.999999, q, q, r, K, T)
        cmin = stulz_call_min(S, S, sigma, sigma, 0.999999, q, q, r, K, T)
        bs = bs_call(S, K, r, q, sigma, T)
        np.testing.assert_allclose(cmax, bs, rtol=1e-3)
        np.testing.assert_allclose(cmin, bs, rtol=1e-3)

    def test_put_max_call_max_parity(self, params):
        """Put-call parity on max: C^max - P^max = e^{-rT}(E[max] - K)."""
        cmax = stulz_call_max(**params)
        pmax = stulz_put_max(**params)
        # E[max] via numerical, then check parity numerically as well
        num_diff = _bivariate_lognormal_expectation(
            lambda s1, s2: max(s1, s2) - params["K"],
            params["S1"], params["S2"], params["sigma1"], params["sigma2"],
            params["rho"], params["q1"], params["q2"], params["r"], params["T"],
        )
        np.testing.assert_allclose(cmax - pmax, num_diff, rtol=3e-3)

    def test_put_min_call_min_parity(self, params):
        cmin = stulz_call_min(**params)
        pmin = stulz_put_min(**params)
        num_diff = _bivariate_lognormal_expectation(
            lambda s1, s2: min(s1, s2) - params["K"],
            params["S1"], params["S2"], params["sigma1"], params["sigma2"],
            params["rho"], params["q1"], params["q2"], params["r"], params["T"],
        )
        np.testing.assert_allclose(cmin - pmin, num_diff, rtol=3e-3)


# ---------------------------------------------------------------------------
# Quanto
# ---------------------------------------------------------------------------

class TestQuanto:
    def test_zero_correlation_recovers_modified_bs(self):
        """When rho_SX = 0, quanto drift adjustment vanishes and price = BS with b = r_f - q."""
        S, K = 100.0, 100.0
        sigma_S, sigma_X = 0.2, 0.1
        r_d, r_f, q = 0.03, 0.02, 0.01
        T = 1.0
        v = quanto_call(S, K, r_d, r_f, q, sigma_S, sigma_X, 0.0, T)
        # equivalent BS: domestic discount, foreign cost-of-carry b = r_f - q
        # i.e., treat S as a domestic asset with q_eff = r_d - (r_f - q)
        q_eff = r_d - (r_f - q)
        v_bs = bs_call(S, K, r_d, q_eff, sigma_S, T)
        np.testing.assert_allclose(v, v_bs, atol=1e-10)

    def test_quanto_drift_sign(self):
        """Positive rho_SX should decrease call value (drift adjustment is negative)."""
        S, K = 100.0, 100.0
        sigma_S, sigma_X = 0.2, 0.15
        r_d, r_f, q = 0.03, 0.02, 0.01
        T = 1.0
        v_pos = quanto_call(S, K, r_d, r_f, q, sigma_S, sigma_X, 0.5, T)
        v_zero = quanto_call(S, K, r_d, r_f, q, sigma_S, sigma_X, 0.0, T)
        v_neg = quanto_call(S, K, r_d, r_f, q, sigma_S, sigma_X, -0.5, T)
        assert v_pos < v_zero < v_neg

    def test_put_call_parity(self):
        S, K = 100.0, 95.0
        sigma_S, sigma_X = 0.22, 0.1
        r_d, r_f, q = 0.04, 0.02, 0.01
        T = 0.75
        rho = 0.3
        c = quanto_call(S, K, r_d, r_f, q, sigma_S, sigma_X, rho, T)
        p = quanto_put(S, K, r_d, r_f, q, sigma_S, sigma_X, rho, T)
        b_quanto = r_f - q - rho * sigma_S * sigma_X
        F_quanto = S * math.exp(b_quanto * T)
        rhs = math.exp(-r_d * T) * (F_quanto - K)
        np.testing.assert_allclose(c - p, rhs, atol=1e-10)
