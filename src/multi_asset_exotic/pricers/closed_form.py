"""Closed-form pricers used as Monte Carlo benchmarks.

Implements:
- Black-Scholes vanilla call/put on a single asset.
- Margrabe (1978) exchange option max(S1 - S2, 0).
- Stulz (1982) call/put on the minimum and maximum of two risky assets.
- Quanto vanilla call/put on a foreign asset settled in domestic currency.

All formulas use the cost-of-carry convention b_i = r - q_i so that the
forward of asset i is F_i = S_i exp(b_i T) and the discount factor is
exp(-r T).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import multivariate_normal, norm


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _bivariate_normal_cdf(a: float, b: float, rho: float) -> float:
    """P(X <= a, Y <= b) where (X, Y) ~ N(0, [[1, rho], [rho, 1]]).

    Degenerate cases:
    - rho =  1: comonotone, returns P(X <= min(a, b)) = Phi(min(a, b)).
    - rho = -1: counter-monotone, returns max(Phi(a) + Phi(b) - 1, 0).
    """
    if abs(rho) >= 1.0:
        from scipy.stats import norm  # local import to avoid circular dep
        if rho >= 1.0:
            return float(norm.cdf(min(a, b)))
        return float(max(norm.cdf(a) + norm.cdf(b) - 1.0, 0.0))
    mean = np.zeros(2)
    cov = np.array([[1.0, rho], [rho, 1.0]])
    return float(multivariate_normal.cdf([a, b], mean=mean, cov=cov))


# ---------------------------------------------------------------------------
# Black-Scholes vanilla
# ---------------------------------------------------------------------------

def bs_call(S: float, K: float, r: float, q: float, sigma: float, T: float) -> float:
    """Black-Scholes call on a single asset with continuous dividend q."""
    if T <= 0.0:
        return max(S - K, 0.0)
    if sigma <= 0.0:
        return math.exp(-r * T) * max(S * math.exp((r - q) * T) - K, 0.0)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return S * math.exp(-q * T) * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)


def bs_put(S: float, K: float, r: float, q: float, sigma: float, T: float) -> float:
    """Black-Scholes put."""
    if T <= 0.0:
        return max(K - S, 0.0)
    if sigma <= 0.0:
        return math.exp(-r * T) * max(K - S * math.exp((r - q) * T), 0.0)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return K * math.exp(-r * T) * norm.cdf(-d2) - S * math.exp(-q * T) * norm.cdf(-d1)


# ---------------------------------------------------------------------------
# Margrabe exchange option (1978)
# ---------------------------------------------------------------------------

def margrabe_price(
    S1: float,
    S2: float,
    sigma1: float,
    sigma2: float,
    rho: float,
    q1: float,
    q2: float,
    T: float,
) -> float:
    """Margrabe (1978) exchange option price: V = E^Q[e^{-rT} max(S1(T) - S2(T), 0)].

    Closed-form is r-independent because the option is on the spread of forwards.
    """
    if T <= 0.0:
        return max(S1 - S2, 0.0)
    sigma = math.sqrt(sigma1 ** 2 - 2.0 * rho * sigma1 * sigma2 + sigma2 ** 2)
    if sigma <= 1e-14:
        # perfectly correlated, equal-vol limit
        F1 = S1 * math.exp(-q1 * T)
        F2 = S2 * math.exp(-q2 * T)
        return max(F1 - F2, 0.0)
    d1 = (math.log(S1 / S2) + (q2 - q1 + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return S1 * math.exp(-q1 * T) * norm.cdf(d1) - S2 * math.exp(-q2 * T) * norm.cdf(d2)


# ---------------------------------------------------------------------------
# Stulz (1982) options on min/max of two assets
# ---------------------------------------------------------------------------

def _stulz_common(
    S1: float, S2: float,
    sigma1: float, sigma2: float, rho: float,
    q1: float, q2: float, r: float, K: float, T: float,
) -> dict:
    sigma = math.sqrt(sigma1 ** 2 - 2.0 * rho * sigma1 * sigma2 + sigma2 ** 2)
    b1 = r - q1
    b2 = r - q2
    sqrtT = math.sqrt(T)
    # d as defined in Haug (2nd ed.) eq. for two-asset min/max
    d = (math.log(S1 / S2) + (b1 - b2 + 0.5 * sigma ** 2) * T) / (sigma * sqrtT)
    y1 = (math.log(S1 / K) + (b1 + 0.5 * sigma1 ** 2) * T) / (sigma1 * sqrtT)
    y2 = (math.log(S2 / K) + (b2 + 0.5 * sigma2 ** 2) * T) / (sigma2 * sqrtT)
    # rho_i: correlation between log(S_i/K) and log(S_1/S_2) under each measure
    rho1 = (sigma1 - rho * sigma2) / sigma
    rho2 = (sigma2 - rho * sigma1) / sigma
    return dict(sigma=sigma, sqrtT=sqrtT, d=d, y1=y1, y2=y2,
                rho1=rho1, rho2=rho2, b1=b1, b2=b2)


def stulz_call_max(
    S1: float, S2: float,
    sigma1: float, sigma2: float, rho: float,
    q1: float, q2: float, r: float, K: float, T: float,
) -> float:
    """Stulz (1982): call on max(S1, S2) with strike K.

    Formula from Haug "Complete Guide to Option Pricing Formulas" 2nd ed.,
    section 2.20 (Two-Asset Min/Max Options).
    """
    if T <= 0.0:
        return max(max(S1, S2) - K, 0.0)
    c = _stulz_common(S1, S2, sigma1, sigma2, rho, q1, q2, r, K, T)
    M = _bivariate_normal_cdf
    sigma1T = sigma1 * c["sqrtT"]
    sigma2T = sigma2 * c["sqrtT"]
    sigmaT = c["sigma"] * c["sqrtT"]
    return (
        S1 * math.exp((c["b1"] - r) * T) * M(c["y1"], c["d"], c["rho1"])
        + S2 * math.exp((c["b2"] - r) * T) * M(c["y2"], -c["d"] + sigmaT, c["rho2"])
        - K * math.exp(-r * T) * (1.0 - M(-c["y1"] + sigma1T,
                                          -c["y2"] + sigma2T,
                                          rho))
    )


def stulz_call_min(
    S1: float, S2: float,
    sigma1: float, sigma2: float, rho: float,
    q1: float, q2: float, r: float, K: float, T: float,
) -> float:
    """Stulz (1982): call on min(S1, S2) with strike K.

    Derived from the identity C^max(K) + C^min(K) = C(S1, K) + C(S2, K),
    where C(S_i, K) is the single-asset Black-Scholes call.
    """
    if T <= 0.0:
        return max(min(S1, S2) - K, 0.0)
    cmax = stulz_call_max(S1, S2, sigma1, sigma2, rho, q1, q2, r, K, T)
    c1 = bs_call(S1, K, r, q1, sigma1, T)
    c2 = bs_call(S2, K, r, q2, sigma2, T)
    return c1 + c2 - cmax


def stulz_put_max(
    S1: float, S2: float,
    sigma1: float, sigma2: float, rho: float,
    q1: float, q2: float, r: float, K: float, T: float,
) -> float:
    """Put on max(S1, S2). Derived from put-call parity on the max:
        P^max(K) = C^max(K) - E^Q[e^{-rT}(max(S1,S2) - K)]
    where E^Q[max(S1,S2)] = F1 + Margrabe(S2 over S1) (or symmetric).
    """
    if T <= 0.0:
        return max(K - max(S1, S2), 0.0)
    cmax = stulz_call_max(S1, S2, sigma1, sigma2, rho, q1, q2, r, K, T)
    # E[max(S1,S2)] = E[S1] + E[(S2 - S1)^+] = F1 + Margrabe(S2|S1)
    F1 = S1 * math.exp((r - q1) * T)
    margrabe_2over1 = margrabe_price(S2, S1, sigma2, sigma1, rho, q2, q1, T)
    # Margrabe returns undiscounted? Check: margrabe_price has no e^{-rT} factor
    # because the option payoff already discounts through forwards.
    # Actually margrabe_price returns the present value E^Q[e^{-rT}(S1-S2)^+]
    # which is r-independent and equals e^{-q1 T} S1 N(d1) - e^{-q2 T} S2 N(d2).
    # So undiscounted E^Q[(S2-S1)^+] = e^{rT} * margrabe_2over1.
    expected_max_undisc = F1 + math.exp(r * T) * margrabe_2over1
    return cmax - math.exp(-r * T) * (expected_max_undisc - K)


def stulz_put_min(
    S1: float, S2: float,
    sigma1: float, sigma2: float, rho: float,
    q1: float, q2: float, r: float, K: float, T: float,
) -> float:
    """Put on min(S1, S2). Derived from put-call parity:
        P^min(K) - C^min(K) = K e^{-rT} - E[e^{-rT} min(S1, S2)].
    """
    if T <= 0.0:
        return max(K - min(S1, S2), 0.0)
    cmin = stulz_call_min(S1, S2, sigma1, sigma2, rho, q1, q2, r, K, T)
    F1 = S1 * math.exp((r - q1) * T)
    F2 = S2 * math.exp((r - q2) * T)
    # E[min] = F1 + F2 - E[max] ; and E[max] = F1 + e^{rT} * margrabe_2over1
    margrabe_2over1 = margrabe_price(S2, S1, sigma2, sigma1, rho, q2, q1, T)
    expected_max_undisc = F1 + math.exp(r * T) * margrabe_2over1
    expected_min_undisc = F1 + F2 - expected_max_undisc
    return cmin + math.exp(-r * T) * (K - expected_min_undisc)


# ---------------------------------------------------------------------------
# Quanto option
# ---------------------------------------------------------------------------

def quanto_call(
    S: float,
    K: float,
    r_d: float,
    r_f: float,
    q: float,
    sigma_S: float,
    sigma_X: float,
    rho_SX: float,
    T: float,
    notional_fx: float = 1.0,
) -> float:
    """Quanto vanilla call on a foreign asset settled at a fixed FX rate.

    Asset S is denominated in foreign currency; FX is X (domestic per foreign).
    Under domestic risk-neutral measure, S has drift
        b_S^Q = r_f - q - rho_SX * sigma_S * sigma_X
    (Girsanov ajustment for measure change). Payoff in domestic ccy:
        notional_fx * max(S(T) - K, 0).

    Parameters
    ----------
    S, K : foreign-denominated asset spot and strike.
    r_d : domestic risk-free rate (discounting).
    r_f : foreign risk-free rate.
    q   : continuous dividend yield on S (foreign).
    sigma_S : volatility of S (in foreign ccy).
    sigma_X : volatility of FX rate X.
    rho_SX  : correlation between Brownian drivers of S and X.
    T : maturity.
    notional_fx : fixed (quanto) FX rate applied to payoff conversion.
    """
    if T <= 0.0:
        return notional_fx * max(S - K, 0.0)
    b_quanto = r_f - q - rho_SX * sigma_S * sigma_X
    F_quanto = S * math.exp(b_quanto * T)
    sqrtT = math.sqrt(T)
    d1 = (math.log(F_quanto / K) + 0.5 * sigma_S ** 2 * T) / (sigma_S * sqrtT)
    d2 = d1 - sigma_S * sqrtT
    return notional_fx * math.exp(-r_d * T) * (F_quanto * norm.cdf(d1) - K * norm.cdf(d2))


def quanto_put(
    S: float,
    K: float,
    r_d: float,
    r_f: float,
    q: float,
    sigma_S: float,
    sigma_X: float,
    rho_SX: float,
    T: float,
    notional_fx: float = 1.0,
) -> float:
    """Quanto vanilla put. Same convention as quanto_call."""
    if T <= 0.0:
        return notional_fx * max(K - S, 0.0)
    b_quanto = r_f - q - rho_SX * sigma_S * sigma_X
    F_quanto = S * math.exp(b_quanto * T)
    sqrtT = math.sqrt(T)
    d1 = (math.log(F_quanto / K) + 0.5 * sigma_S ** 2 * T) / (sigma_S * sqrtT)
    d2 = d1 - sigma_S * sqrtT
    return notional_fx * math.exp(-r_d * T) * (K * norm.cdf(-d2) - F_quanto * norm.cdf(-d1))
