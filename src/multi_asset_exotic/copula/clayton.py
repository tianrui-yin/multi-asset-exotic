"""Clayton copula: Archimedean family with asymmetric lower tail dependence.

The Clayton copula generator is psi(t) = (1 + t)^(-1/theta), giving

    C(u_1, ..., u_d; theta) = (sum_i u_i^(-theta) - d + 1)^(-1/theta)

for theta > 0. The copula is exchangeable: a single scalar parameter theta
controls every pair's dependence (no correlation matrix).

Tail dependence (per pair, independent of d):
    lambda_L = 2^(-1/theta)        (lower)
    lambda_U = 0                   (upper)

Hence Clayton is the canonical model for "lower-only" tail dependence -- the
opposite asymmetric mirror of the Gumbel copula. Compared with the
radially symmetric Student-t copula, Clayton concentrates joint extreme
losses without affecting joint upside.

Sampling
--------
Marshall-Olkin / frailty representation:
    Y       ~ Gamma(shape=1/theta, scale=1)
    E_i     ~ Exp(1), independent, i = 1, ..., d
    U_i     = (1 + E_i / Y)^(-1/theta)

Then (U_1, ..., U_d) follows the Clayton copula with parameter theta.
"""

from __future__ import annotations

import numpy as np

from .base import Copula


class ClaytonCopula(Copula):
    """Exchangeable Clayton copula in dimension ``dim`` with parameter ``theta``.

    Parameters
    ----------
    dim : Number of marginals (>= 2).
    theta : Strictly positive dependence parameter. Higher theta -> stronger
        dependence; theta -> 0 recovers the independence copula; theta -> inf
        the comonotonic copula.
    """

    def __init__(self, dim: int, theta: float) -> None:
        if dim < 2:
            raise ValueError(f"dim must be >= 2, got {dim}")
        if theta <= 0.0:
            raise ValueError(f"theta must be positive, got {theta}")
        self._dim = int(dim)
        self.theta = float(theta)

    @property
    def n_assets(self) -> int:
        return self._dim

    def sample(self, n_paths: int, rng: np.random.Generator) -> np.ndarray:
        if n_paths <= 0:
            raise ValueError(f"n_paths must be positive, got {n_paths}")
        # frailty Y ~ Gamma(1/theta, 1)
        Y = rng.gamma(shape=1.0 / self.theta, scale=1.0, size=n_paths)
        # E_i ~ Exp(1), independent across i
        E = rng.exponential(scale=1.0, size=(n_paths, self._dim))
        U = (1.0 + E / Y[:, None]) ** (-1.0 / self.theta)
        return U

    def tail_dependence_lower(self) -> float:
        return float(2.0 ** (-1.0 / self.theta))

    def tail_dependence_upper(self) -> float:
        return 0.0

    def kendall_tau(self) -> float:
        """Kendall's tau as a function of theta: tau = theta / (theta + 2)."""
        return float(self.theta / (self.theta + 2.0))

    def __repr__(self) -> str:
        return (f"ClaytonCopula(dim={self._dim}, theta={self.theta:.4f}, "
                f"lambda_L={self.tail_dependence_lower():.4f})")
