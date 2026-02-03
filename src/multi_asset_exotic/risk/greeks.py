"""Correlation Greeks via finite differences on the correlation matrix.

The pricing function is provided as a closure
    price_fn(market: MarketParams) -> float
to decouple Greek computation from the specific MC pricer / product / paths.

For each bumped scenario we always rebuild MarketParams (so PSD validation runs)
and let the caller re-seed the simulator inside ``price_fn``; passing the same
seed at every call gives a low-variance finite-difference estimate.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from ..core.correlation import repair_correlation
from ..core.market import MarketParams


def _shifted_correlation(corr: np.ndarray, mask: np.ndarray, eps: float) -> np.ndarray:
    new = corr + eps * mask
    new = np.clip(new, -0.999, 0.999)
    np.fill_diagonal(new, 1.0)
    new = 0.5 * (new + new.T)
    return repair_correlation(new)


def _make_market(base: MarketParams, new_corr: np.ndarray) -> MarketParams:
    return MarketParams(
        assets=base.assets,
        correlation=new_corr,
        risk_free=base.risk_free,
    )


def correlation_vega(
    price_fn: Callable[[MarketParams], float],
    base_market: MarketParams,
    bump_size: float = 0.01,
) -> float:
    """Central-difference Greek for a parallel shift of all off-diagonal entries.

    dV/d(rho_parallel) ~= (V(rho + h) - V(rho - h)) / (2h),
    where the bump is applied uniformly to every off-diagonal element of the
    correlation matrix (with PSD repair after clipping).
    """
    n = base_market.n_assets
    mask = np.ones((n, n)) - np.eye(n)
    mkt_up = _make_market(base_market,
                          _shifted_correlation(base_market.correlation, mask, bump_size))
    mkt_dn = _make_market(base_market,
                          _shifted_correlation(base_market.correlation, mask, -bump_size))
    pv_up = price_fn(mkt_up)
    pv_dn = price_fn(mkt_dn)
    return (pv_up - pv_dn) / (2.0 * bump_size)


def pairwise_correlation_greeks(
    price_fn: Callable[[MarketParams], float],
    base_market: MarketParams,
    bump_size: float = 0.01,
) -> np.ndarray:
    """Central-difference matrix of pairwise correlation Greeks.

    Returns a symmetric (n, n) array G with G[i, j] = dV/d(rho_{ij}) for i != j
    and 0 on the diagonal. Each entry is obtained by bumping rho_{ij} (and rho_{ji})
    only, leaving every other entry unchanged.
    """
    n = base_market.n_assets
    out = np.zeros((n, n))
    base_corr = base_market.correlation
    for i in range(n):
        for j in range(i + 1, n):
            mask = np.zeros((n, n))
            mask[i, j] = 1.0
            mask[j, i] = 1.0
            mkt_up = _make_market(base_market,
                                  _shifted_correlation(base_corr, mask, bump_size))
            mkt_dn = _make_market(base_market,
                                  _shifted_correlation(base_corr, mask, -bump_size))
            g = (price_fn(mkt_up) - price_fn(mkt_dn)) / (2.0 * bump_size)
            out[i, j] = g
            out[j, i] = g
    return out
