"""Multi-asset geometric Brownian motion simulator under risk-neutral measure."""

from __future__ import annotations

import logging

import numpy as np
from scipy.stats import norm

from .correlation import cholesky_factor
from .market import MarketParams

_logger = logging.getLogger(__name__)

COPULA_CLIP_RATE_WARN = 1e-4
"""Warn when more than this fraction of copula draws have to be clipped to
avoid +/- inf in the inverse normal CDF. Heavy clipping biases the
distribution toward smaller jumps and undervalues far-tail option payoffs."""


def simulate_terminal_with_copula(
    market: MarketParams,
    copula,
    T: float,
    n_paths: int,
    seed: int | None = None,
) -> np.ndarray:
    """Sample asset terminal values under a custom copula on the log returns.

    Marginals remain lognormal with the same drift and vol as MultiAssetGBM,
    but the dependence is governed by the supplied copula (e.g. StudentTCopula
    instead of the implicit Gaussian copula).

    Returns S of shape (n_paths, n_assets).
    """
    if copula.n_assets != market.n_assets:
        raise ValueError(
            f"copula dimension {copula.n_assets} != market n_assets "
            f"{market.n_assets}"
        )
    rng = np.random.default_rng(seed)
    U = copula.sample(n_paths, rng)
    eps = 1e-12
    n_clipped = int(((U < eps) | (U > 1.0 - eps)).sum())
    if n_clipped > COPULA_CLIP_RATE_WARN * U.size:
        _logger.warning(
            "simulate_terminal_with_copula: %d / %d copula draws clipped "
            "to [%.0e, 1 - %.0e] (rate %.2e). Heavy clipping biases far-tail "
            "option premia downward; consider richer copula representation.",
            n_clipped, U.size, eps, eps, n_clipped / U.size,
        )
    U = np.clip(U, eps, 1.0 - eps)
    Z = norm.ppf(U)
    spots = market.spots
    vols = market.vols
    drift = (market.risk_free - market.dividends - 0.5 * vols ** 2) * T
    diffusion = vols * np.sqrt(T)
    log_returns = drift + diffusion * Z
    return spots * np.exp(log_returns)


class MultiAssetGBM:
    """Correlated multi-asset GBM simulator.

    Each asset follows
        dS_i / S_i = (r - q_i) dt + sigma_i dW_i,
    with d<W_i, W_j> = rho_{ij} dt under the domestic risk-neutral measure Q.

    The Cholesky factor L of the correlation matrix is precomputed once.
    """

    def __init__(self, market: MarketParams, seed: int | None = None) -> None:
        self.market = market
        self._L = cholesky_factor(market.correlation)
        self._rng = np.random.default_rng(seed)

    @property
    def n_assets(self) -> int:
        return self.market.n_assets

    def _normal(self, shape: tuple[int, ...], antithetic: bool) -> np.ndarray:
        """Standard normal samples, optionally antithetic along the first axis.

        When antithetic=True, shape[0] must be even; the second half is the
        sign-flipped mirror of the first.
        """
        if antithetic:
            if shape[0] % 2 != 0:
                raise ValueError("antithetic requires an even number of paths")
            half = shape[0] // 2
            Z_half = self._rng.standard_normal((half, *shape[1:]))
            return np.concatenate([Z_half, -Z_half], axis=0)
        return self._rng.standard_normal(shape)

    def simulate_terminal(
        self,
        T: float,
        n_paths: int,
        antithetic: bool = True,
    ) -> np.ndarray:
        """Sample asset values at maturity T.

        Returns an array S of shape (n_paths, n_assets) with
            S[p, i] = S_i(T) along path p.
        """
        if T <= 0.0:
            raise ValueError(f"T must be positive, got {T}")
        if n_paths <= 0:
            raise ValueError(f"n_paths must be positive, got {n_paths}")

        n = self.n_assets
        spots = self.market.spots
        vols = self.market.vols
        divs = self.market.dividends
        r = self.market.risk_free

        drift = (r - divs - 0.5 * vols ** 2) * T
        diffusion = vols * np.sqrt(T)

        Z = self._normal((n_paths, n), antithetic)
        W = Z @ self._L.T
        log_returns = drift + diffusion * W
        return spots * np.exp(log_returns)

    def simulate_paths(
        self,
        T: float,
        n_steps: int,
        n_paths: int,
        antithetic: bool = True,
    ) -> np.ndarray:
        """Sample full asset paths on a uniform grid of n_steps + 1 nodes.

        Returns S of shape (n_paths, n_steps + 1, n_assets) with S[:, 0, :] = S0
        and S[:, -1, :] the maturity values.
        """
        if T <= 0.0:
            raise ValueError(f"T must be positive, got {T}")
        if n_steps <= 0:
            raise ValueError(f"n_steps must be positive, got {n_steps}")
        if n_paths <= 0:
            raise ValueError(f"n_paths must be positive, got {n_paths}")

        n = self.n_assets
        spots = self.market.spots
        vols = self.market.vols
        divs = self.market.dividends
        r = self.market.risk_free
        dt = T / n_steps

        drift = (r - divs - 0.5 * vols ** 2) * dt
        diffusion = vols * np.sqrt(dt)

        Z = self._normal((n_paths, n_steps, n), antithetic)
        W = Z @ self._L.T
        log_increments = drift + diffusion * W

        log_S = np.empty((n_paths, n_steps + 1, n))
        log_S[:, 0, :] = np.log(spots)
        log_S[:, 1:, :] = np.log(spots) + np.cumsum(log_increments, axis=1)
        return np.exp(log_S)
