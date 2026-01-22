"""Quanto vanilla options as terminal products on a 2-asset (S, X) market.

The quanto drift adjustment for the underlying S is encoded by the caller
in the market setup: see ``build_quanto_market``. Under the domestic
risk-neutral measure Q^d:

    dS / S = (r_f - q - rho_SX sigma_S sigma_X) dt + sigma_S dW_S
    dX / X = (r_d - r_f) dt + sigma_X dW_X
    d<W_S, W_X> = rho_SX dt

The payoff is paid in domestic currency at a fixed FX rate (notional_fx),
hence depends only on S(T).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.market import MarketParams
from .base import TerminalProduct


@dataclass(frozen=True)
class QuantoCall(TerminalProduct):
    """Quanto vanilla call. Underlying index ``underlying_index`` in the 2-asset market.
    Payoff at maturity: notional_fx * max(S(T) - K, 0), settled in domestic ccy."""

    strike: float
    underlying_index: int = 0
    notional_fx: float = 1.0

    def terminal_payoff(self, terminal: np.ndarray) -> np.ndarray:
        S_T = terminal[:, self.underlying_index]
        return self.notional_fx * np.maximum(S_T - self.strike, 0.0)


@dataclass(frozen=True)
class QuantoPut(TerminalProduct):
    """Quanto vanilla put: payoff = notional_fx * max(K - S(T), 0)."""

    strike: float
    underlying_index: int = 0
    notional_fx: float = 1.0

    def terminal_payoff(self, terminal: np.ndarray) -> np.ndarray:
        S_T = terminal[:, self.underlying_index]
        return self.notional_fx * np.maximum(self.strike - S_T, 0.0)


def build_quanto_market(
    S0: float,
    X0: float,
    sigma_S: float,
    sigma_X: float,
    rho_SX: float,
    r_d: float,
    r_f: float,
    q: float,
) -> MarketParams:
    """Construct a 2-asset MarketParams that encodes the quanto dynamics.

    Under the resulting market (domestic Q-measure with rate r_d), the simulated
    forwards satisfy
        E[S(T)] = S0 * exp((r_f - q - rho_SX sigma_S sigma_X) * T),
        E[X(T)] = X0 * exp((r_d - r_f) * T),
    by setting effective dividends:
        q_eff_S = r_d - r_f + q + rho_SX sigma_S sigma_X,
        q_eff_X = r_f.
    """
    q_eff_S = r_d - r_f + q + rho_SX * sigma_S * sigma_X
    q_eff_X = r_f
    correlation = np.array([[1.0, rho_SX], [rho_SX, 1.0]])
    return MarketParams.from_arrays(
        spots=[S0, X0],
        vols=[sigma_S, sigma_X],
        correlation=correlation,
        dividends=[q_eff_S, q_eff_X],
        risk_free=r_d,
        names=["S_foreign", "X_fx"],
    )
