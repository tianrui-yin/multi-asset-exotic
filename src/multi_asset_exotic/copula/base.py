"""Copula abstract interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Copula(ABC):
    """A copula C(u_1, ..., u_d).

    Samples are returned as uniform [0, 1]^d random variates; the marginal
    distribution of any component must be Uniform(0, 1) by construction.
    """

    @property
    @abstractmethod
    def n_assets(self) -> int:
        """Dimension d of the copula."""

    @abstractmethod
    def sample(self, n_paths: int, rng: np.random.Generator) -> np.ndarray:
        """Sample n_paths uniform draws. Returns (n_paths, n_assets) in (0, 1)."""

    def tail_dependence_lower(self) -> float:
        """Lower tail dependence coefficient lambda_L if available."""
        raise NotImplementedError

    def tail_dependence_upper(self) -> float:
        """Upper tail dependence coefficient lambda_U if available."""
        raise NotImplementedError
