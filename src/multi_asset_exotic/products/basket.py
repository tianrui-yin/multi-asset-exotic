"""Basket options used for implied correlation extraction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .base import TerminalProduct


@dataclass(frozen=True)
class BasketCall(TerminalProduct):
    """Weighted basket call on absolute prices: max(sum_i w_i S_i(T) - K, 0)."""

    weights: tuple[float, ...]
    strike: float
    notional: float = 1.0

    def terminal_payoff(self, terminal: np.ndarray) -> np.ndarray:
        weights = np.asarray(self.weights, dtype=float)
        if weights.size != terminal.shape[1]:
            raise ValueError(
                f"weights length {weights.size} does not match n_assets "
                f"{terminal.shape[1]}"
            )
        basket = terminal @ weights
        return self.notional * np.maximum(basket - self.strike, 0.0)


@dataclass(frozen=True)
class PerformanceBasketCall(TerminalProduct):
    """Performance basket call: max(sum_i w_i S_i(T)/S_i(0) - K, 0)."""

    weights: tuple[float, ...]
    initial_spots: tuple[float, ...]
    strike: float
    notional: float = 1.0

    def terminal_payoff(self, terminal: np.ndarray) -> np.ndarray:
        weights = np.asarray(self.weights, dtype=float)
        spots = np.asarray(self.initial_spots, dtype=float)
        perf = terminal / spots
        basket = perf @ weights
        return self.notional * np.maximum(basket - self.strike, 0.0)
