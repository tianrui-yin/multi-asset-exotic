"""Dispersion options on multiple assets.

All terminal products: payoff evaluated at maturity only. The MC pricer
calls discounted_payoff(terminal, market, T) where ``terminal`` has shape
(n_paths, n_assets).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .base import TerminalProduct


@dataclass(frozen=True)
class WorstOfCall(TerminalProduct):
    """Call on the minimum of asset prices: max(min_i S_i(T) - K, 0).

    Strike K is in absolute level (price units). For a "relative" worst-of
    call on performances S_i(T)/S_i(0), see WorstOfPerformanceCall.
    """

    strike: float
    notional: float = 1.0

    def terminal_payoff(self, terminal: np.ndarray) -> np.ndarray:
        worst = terminal.min(axis=1)
        return self.notional * np.maximum(worst - self.strike, 0.0)


@dataclass(frozen=True)
class WorstOfPut(TerminalProduct):
    """Put on the minimum: max(K - min_i S_i(T), 0)."""

    strike: float
    notional: float = 1.0

    def terminal_payoff(self, terminal: np.ndarray) -> np.ndarray:
        worst = terminal.min(axis=1)
        return self.notional * np.maximum(self.strike - worst, 0.0)


@dataclass(frozen=True)
class BestOfCall(TerminalProduct):
    """Call on the maximum: max(max_i S_i(T) - K, 0)."""

    strike: float
    notional: float = 1.0

    def terminal_payoff(self, terminal: np.ndarray) -> np.ndarray:
        best = terminal.max(axis=1)
        return self.notional * np.maximum(best - self.strike, 0.0)


@dataclass(frozen=True)
class BestOfPut(TerminalProduct):
    """Put on the maximum: max(K - max_i S_i(T), 0)."""

    strike: float
    notional: float = 1.0

    def terminal_payoff(self, terminal: np.ndarray) -> np.ndarray:
        best = terminal.max(axis=1)
        return self.notional * np.maximum(self.strike - best, 0.0)


@dataclass(frozen=True)
class RainbowExchange(TerminalProduct):
    """Exchange option: max(S_i(T) - S_j(T), 0). Generalises Margrabe (1978)."""

    long_index: int = 0
    short_index: int = 1
    notional: float = 1.0

    def terminal_payoff(self, terminal: np.ndarray) -> np.ndarray:
        return self.notional * np.maximum(
            terminal[:, self.long_index] - terminal[:, self.short_index], 0.0
        )


@dataclass(frozen=True)
class OutperformanceOption(TerminalProduct):
    """Option on the spread of normalised performances:
        max(S_i(T)/S_i(0) - S_j(T)/S_j(0), 0).

    Initial spots ``initial_long``, ``initial_short`` are baked in at
    construction; the MC pricer only passes terminal values.
    """

    long_index: int
    short_index: int
    initial_long: float
    initial_short: float
    notional: float = 1.0

    def terminal_payoff(self, terminal: np.ndarray) -> np.ndarray:
        perf_long = terminal[:, self.long_index] / self.initial_long
        perf_short = terminal[:, self.short_index] / self.initial_short
        return self.notional * np.maximum(perf_long - perf_short, 0.0)


@dataclass(frozen=True)
class IndividuallyCappedBasketCall(TerminalProduct):
    """ICBC: max(sum_i w_i * min(S_i(T)/S_i(0), cap_i) - K, 0).

    Each asset performance is individually capped at ``caps[i]`` before being
    weighted into the basket. With caps -> infinity this degenerates into a
    standard performance basket call.
    """

    weights: tuple[float, ...]
    caps: tuple[float, ...]
    initial_spots: tuple[float, ...]
    strike: float
    notional: float = 1.0

    def __post_init__(self) -> None:
        n = len(self.weights)
        if not (len(self.caps) == n == len(self.initial_spots)):
            raise ValueError("weights, caps, initial_spots must have same length")

    def terminal_payoff(self, terminal: np.ndarray) -> np.ndarray:
        spots = np.asarray(self.initial_spots, dtype=float)
        caps = np.asarray(self.caps, dtype=float)
        weights = np.asarray(self.weights, dtype=float)
        perf = terminal / spots  # (n_paths, n_assets)
        capped = np.minimum(perf, caps)
        basket = capped @ weights
        return self.notional * np.maximum(basket - self.strike, 0.0)
