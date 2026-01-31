"""Student-t copula with degrees of freedom nu, exhibits tail dependence."""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import t as student_t

from ..core.correlation import cholesky_factor
from .base import Copula


class StudentTCopula(Copula):
    """Student-t copula:

        C(u_1, ..., u_d; nu, Sigma) =
            t_nu^d(t_nu^{-1}(u_1), ..., t_nu^{-1}(u_d); Sigma).

    Both lower and upper tail dependence are positive and equal:
        lambda = 2 * t_{nu+1}(-sqrt((nu + 1)(1 - rho) / (1 + rho))).
    """

    def __init__(self, correlation: np.ndarray, nu: float) -> None:
        if nu <= 0.0:
            raise ValueError(f"nu must be positive, got {nu}")
        self._corr = np.asarray(correlation, dtype=float)
        self._L = cholesky_factor(self._corr)
        self.nu = float(nu)

    @property
    def n_assets(self) -> int:
        return self._corr.shape[0]

    @property
    def correlation(self) -> np.ndarray:
        return self._corr

    def sample(self, n_paths: int, rng: np.random.Generator) -> np.ndarray:
        Z = rng.standard_normal((n_paths, self.n_assets))
        Y = Z @ self._L.T
        # chi-squared scaling for the multivariate t
        W = rng.chisquare(self.nu, size=n_paths)
        scale = np.sqrt(self.nu / W)  # shape (n_paths,)
        T = Y * scale[:, None]  # each row is multivariate t_nu with scale matrix corr
        return student_t.cdf(T, df=self.nu)

    def tail_dependence_lower(self) -> float:
        """Returns the bivariate lambda (assumes the relevant pair has the same rho).

        Defined per pair (i, j); for a constant-correlation matrix this is a single
        value. For a non-constant matrix, callers should compute pairwise values.
        """
        rho = self._average_off_diagonal()
        return self._pairwise_tail_dependence(rho)

    def tail_dependence_upper(self) -> float:
        # t-copula is radially symmetric -> upper = lower
        return self.tail_dependence_lower()

    def _average_off_diagonal(self) -> float:
        n = self.n_assets
        if n < 2:
            return 1.0
        off = self._corr[~np.eye(n, dtype=bool)]
        return float(off.mean())

    def _pairwise_tail_dependence(self, rho_pair: float) -> float:
        if rho_pair <= -1.0:
            return 0.0
        if rho_pair >= 1.0:
            return 1.0
        arg = -math.sqrt((self.nu + 1.0) * (1.0 - rho_pair) / (1.0 + rho_pair))
        return float(2.0 * student_t.cdf(arg, df=self.nu + 1.0))
