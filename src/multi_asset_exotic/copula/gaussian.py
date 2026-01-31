"""Gaussian copula. Used to sample correlated uniform marginals."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from ..core.correlation import cholesky_factor
from .base import Copula


class GaussianCopula(Copula):
    """Gaussian copula with correlation matrix Sigma:
        C(u_1, ..., u_d) = Phi_d(Phi^{-1}(u_1), ..., Phi^{-1}(u_d); Sigma).

    Lower / upper tail dependence: 0 for any rho < 1.
    """

    def __init__(self, correlation: np.ndarray) -> None:
        self._corr = np.asarray(correlation, dtype=float)
        self._L = cholesky_factor(self._corr)

    @property
    def n_assets(self) -> int:
        return self._corr.shape[0]

    @property
    def correlation(self) -> np.ndarray:
        return self._corr

    def sample(self, n_paths: int, rng: np.random.Generator) -> np.ndarray:
        Z = rng.standard_normal((n_paths, self.n_assets))
        Y = Z @ self._L.T  # Y_i ~ N(0, 1) with corr Sigma
        return norm.cdf(Y)

    def tail_dependence_lower(self) -> float:
        return 0.0

    def tail_dependence_upper(self) -> float:
        return 0.0
