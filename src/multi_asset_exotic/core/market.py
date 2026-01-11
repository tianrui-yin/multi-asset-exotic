"""Market and asset parameter containers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class AssetParams:
    """Parameters for a single underlying asset under risk-neutral measure.

    Attributes:
        spot: Initial spot price S_0 > 0.
        vol: Annualized lognormal volatility sigma > 0.
        dividend: Continuous dividend yield q (or repo cost).
        name: Optional label for reporting.
    """

    spot: float
    vol: float
    dividend: float = 0.0
    name: str = ""

    def __post_init__(self) -> None:
        if self.spot <= 0.0:
            raise ValueError(f"spot must be positive, got {self.spot}")
        if self.vol <= 0.0:
            raise ValueError(f"vol must be positive, got {self.vol}")


@dataclass(frozen=True)
class MarketParams:
    """Multi-asset market under a single domestic risk-neutral measure.

    Attributes:
        assets: Tuple of AssetParams in fixed order; index defines asset id.
        correlation: (n, n) symmetric PSD matrix with unit diagonal.
        risk_free: Domestic risk-free rate r (continuously compounded).
    """

    assets: tuple[AssetParams, ...]
    correlation: np.ndarray
    risk_free: float = 0.0

    def __post_init__(self) -> None:
        n = len(self.assets)
        if n == 0:
            raise ValueError("at least one asset required")
        rho = np.asarray(self.correlation, dtype=float)
        if rho.shape != (n, n):
            raise ValueError(
                f"correlation shape {rho.shape} does not match n_assets={n}"
            )
        if not np.allclose(rho, rho.T, atol=1e-10):
            raise ValueError("correlation matrix must be symmetric")
        if not np.allclose(np.diag(rho), 1.0, atol=1e-10):
            raise ValueError("correlation matrix must have unit diagonal")
        object.__setattr__(self, "correlation", rho)

    @property
    def n_assets(self) -> int:
        return len(self.assets)

    @property
    def spots(self) -> np.ndarray:
        return np.array([a.spot for a in self.assets], dtype=float)

    @property
    def vols(self) -> np.ndarray:
        return np.array([a.vol for a in self.assets], dtype=float)

    @property
    def dividends(self) -> np.ndarray:
        return np.array([a.dividend for a in self.assets], dtype=float)

    @classmethod
    def from_arrays(
        cls,
        spots: Sequence[float],
        vols: Sequence[float],
        correlation: np.ndarray,
        dividends: Sequence[float] | None = None,
        risk_free: float = 0.0,
        names: Sequence[str] | None = None,
    ) -> "MarketParams":
        spots = list(spots)
        vols = list(vols)
        n = len(spots)
        if dividends is None:
            dividends = [0.0] * n
        if names is None:
            names = [f"S{i+1}" for i in range(n)]
        assets = tuple(
            AssetParams(spot=spots[i], vol=vols[i], dividend=dividends[i], name=names[i])
            for i in range(n)
        )
        return cls(assets=assets, correlation=np.asarray(correlation, dtype=float),
                   risk_free=risk_free)
