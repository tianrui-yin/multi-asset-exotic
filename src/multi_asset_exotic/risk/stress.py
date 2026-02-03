"""Correlation matrix stress tests."""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from ..core.correlation import repair_correlation
from ..core.market import MarketParams


def _shift_off_diagonal(corr: np.ndarray, eps: float) -> np.ndarray:
    n = corr.shape[0]
    mask = np.ones((n, n)) - np.eye(n)
    new = corr + eps * mask
    new = np.clip(new, -0.999, 0.999)
    np.fill_diagonal(new, 1.0)
    new = 0.5 * (new + new.T)
    return repair_correlation(new)


def correlation_parallel_stress(
    price_fn: Callable[[MarketParams], float],
    base_market: MarketParams,
    shifts: Sequence[float],
) -> dict[float, float]:
    """Reprice the product under parallel shifts of the correlation matrix.

    Returns dict mapping ``shift -> price``. Useful for plotting the
    correlation P&L profile or for risk-limit attribution.
    """
    out: dict[float, float] = {}
    for eps in shifts:
        shifted = _shift_off_diagonal(base_market.correlation, eps)
        market = MarketParams(
            assets=base_market.assets,
            correlation=shifted,
            risk_free=base_market.risk_free,
        )
        out[float(eps)] = price_fn(market)
    return out
