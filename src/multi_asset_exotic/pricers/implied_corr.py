"""Implied correlation extractor from basket option market prices.

We assume a one-parameter constant-correlation model: rho_ij = rho for i != j.
Given a market price for an index/basket option, we invert MC pricing for
this rho via Brent's method.

To keep the objective function smooth and monotone in rho, the same RNG seed
is reused for every Brent step so that only the Cholesky factor changes
across the search.
"""

from __future__ import annotations

from dataclasses import dataclass

from scipy.optimize import brentq

from ..core.correlation import build_constant_correlation
from ..core.market import MarketParams
from ..core.simulation import MultiAssetGBM
from ..products.base import TerminalProduct
from .mc import MCPricer


@dataclass(frozen=True)
class ImpliedCorrResult:
    rho_implied: float
    iterations: int
    final_residual: float


def implied_correlation_constant(
    product: TerminalProduct,
    base_market: MarketParams,
    target_price: float,
    T: float,
    n_paths: int = 100_000,
    seed: int = 0,
    bracket: tuple[float, float] = (-0.95, 0.999),
    xtol: float = 1e-4,
) -> ImpliedCorrResult:
    """Solve for the constant correlation rho that reproduces ``target_price``.

    Parameters
    ----------
    product : TerminalProduct (e.g. BasketCall)
    base_market : provides spots, vols, dividends, risk_free. Its correlation
        is ignored and replaced by a constant-rho matrix during the search.
    target_price : observed market price to match.
    T : option maturity.
    n_paths, seed : MC settings; seed is held fixed across Brent iterations
        for smoothness.
    bracket : initial Brent bracket; lower bound must give MC price below
        target (rho close to -1/(n-1) where n = number of assets).
    xtol : tolerance on rho.
    """
    n = base_market.n_assets
    assets = base_market.assets
    r = base_market.risk_free
    # lowest admissible constant correlation that still gives a PSD matrix
    lower = max(bracket[0], -1.0 / (n - 1) + 1e-6) if n >= 2 else bracket[0]
    upper = min(bracket[1], 0.999)
    iter_count = [0]

    def f(rho: float) -> float:
        iter_count[0] += 1
        cm = build_constant_correlation(n, rho)
        market = MarketParams(assets=assets, correlation=cm, risk_free=r)
        sim = MultiAssetGBM(market, seed=seed)
        pricer = MCPricer(sim)
        return pricer.price(product, T=T, n_paths=n_paths).price - target_price

    f_lo = f(lower)
    f_hi = f(upper)
    if f_lo * f_hi > 0.0:
        raise ValueError(
            f"target price {target_price} not bracketed by [rho={lower}, "
            f"f={f_lo:.4g}] and [rho={upper}, f={f_hi:.4g}]"
        )
    rho_imp, info = brentq(
        f, lower, upper, xtol=xtol, maxiter=100, full_output=True,
    )
    if not info.converged:
        raise RuntimeError(
            f"Brent did not converge: flag={info.flag!r}, "
            f"iterations={info.iterations}, function_calls={info.function_calls}"
        )
    residual = f(rho_imp)
    # ensure the residual is small relative to the target price; for nearly
    # flat objectives (deep OTM baskets where MC noise dominates) Brent can
    # converge in rho but with a meaningless residual in price.
    tol_price = max(1e-6, 1e-3 * abs(target_price))
    if abs(residual) > tol_price:
        raise RuntimeError(
            f"Brent converged in rho but residual price {residual:.3e} "
            f"exceeds tolerance {tol_price:.3e}; the MC objective may be too "
            "noisy at this strike. Increase n_paths or widen xtol."
        )
    return ImpliedCorrResult(
        rho_implied=float(rho_imp),
        iterations=iter_count[0],
        final_residual=float(residual),
    )


def correlation_skew(
    product_factory,
    base_market: MarketParams,
    market_prices: dict[float, float],
    T: float,
    n_paths: int = 100_000,
    seed: int = 0,
) -> dict[float, float]:
    """Compute implied correlation across a grid of strikes.

    Parameters
    ----------
    product_factory : callable strike -> TerminalProduct
        Builds the basket product for a given strike.
    base_market : market template (correlation ignored).
    market_prices : dict mapping strike -> observed market price.

    Returns
    -------
    dict mapping strike -> implied rho.
    """
    out: dict[float, float] = {}
    for K, price in market_prices.items():
        product = product_factory(K)
        res = implied_correlation_constant(
            product=product,
            base_market=base_market,
            target_price=price,
            T=T,
            n_paths=n_paths,
            seed=seed,
        )
        out[float(K)] = res.rho_implied
    return out
