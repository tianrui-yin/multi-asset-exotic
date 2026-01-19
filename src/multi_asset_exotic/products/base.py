"""Abstract product interface for Monte Carlo pricing.

Two flavours:
- TerminalProduct: payoff depends only on S(T); MC uses simulate_terminal.
- Product (general): payoff depends on the full trajectory; MC uses simulate_paths.

All products return *discounted* present values per simulated path so that
products with intermediate cash flows (e.g. autocallables) can apply their
own discount factors.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

import numpy as np

from ..core.market import MarketParams


class Product(ABC):
    """Generic path-dependent product. Override needs_paths and discounted_payoff."""

    needs_paths: bool = True

    @abstractmethod
    def discounted_payoff(
        self,
        samples: np.ndarray,
        market: MarketParams,
        T: float,
    ) -> np.ndarray:
        """Return discounted PV per path.

        Parameters
        ----------
        samples : array of shape (n_paths, n_assets) if needs_paths is False,
                  or (n_paths, n_steps + 1, n_assets) if True.
        market  : MarketParams used to fetch risk-free rate, etc.
        T       : maturity in years.
        """


class TerminalProduct(Product):
    """Convenience base for European products with payoff at maturity only."""

    needs_paths: bool = False

    @abstractmethod
    def terminal_payoff(self, terminal: np.ndarray) -> np.ndarray:
        """Undiscounted payoff per path; ``terminal`` has shape (n_paths, n_assets)."""

    def discounted_payoff(
        self,
        samples: np.ndarray,
        market: MarketParams,
        T: float,
    ) -> np.ndarray:
        if samples.ndim != 2:
            raise ValueError(
                f"TerminalProduct expects terminal samples of shape "
                f"(n_paths, n_assets); got {samples.shape}"
            )
        return math.exp(-market.risk_free * T) * self.terminal_payoff(samples)
