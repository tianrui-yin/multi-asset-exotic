"""Monte Carlo pricer wrapping a MultiAssetGBM simulator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.simulation import MultiAssetGBM
from ..products.base import Product


@dataclass(frozen=True)
class PriceResult:
    """MC price with standard error and 95% confidence interval."""

    price: float
    std_error: float
    n_paths: int

    @property
    def ci95(self) -> tuple[float, float]:
        return (self.price - 1.96 * self.std_error,
                self.price + 1.96 * self.std_error)

    @property
    def ci95_half_width(self) -> float:
        return 1.96 * self.std_error

    def __repr__(self) -> str:
        lo, hi = self.ci95
        return (f"PriceResult(price={self.price:.6f}, se={self.std_error:.6f}, "
                f"95% CI=[{lo:.6f}, {hi:.6f}], n={self.n_paths})")


class MCPricer:
    """Generic MC pricer. Routes the request to terminal or full-path simulation
    based on the product's ``needs_paths`` flag.
    """

    def __init__(self, simulator: MultiAssetGBM) -> None:
        self.simulator = simulator

    def price(
        self,
        product: Product,
        T: float,
        n_paths: int,
        n_steps: int | None = None,
        antithetic: bool = True,
    ) -> PriceResult:
        market = self.simulator.market
        if product.needs_paths:
            if n_steps is None:
                raise ValueError(
                    "n_steps must be provided for path-dependent products"
                )
            samples = self.simulator.simulate_paths(
                T=T, n_steps=n_steps, n_paths=n_paths, antithetic=antithetic
            )
        else:
            samples = self.simulator.simulate_terminal(
                T=T, n_paths=n_paths, antithetic=antithetic
            )
        pv = product.discounted_payoff(samples, market, T)
        if pv.ndim != 1 or pv.shape[0] != n_paths:
            raise ValueError(
                f"discounted_payoff returned shape {pv.shape}, expected ({n_paths},)"
            )
        mean = float(pv.mean())
        # antithetic pairs make individual draws non-iid -> use sample std as
        # a conservative estimator of the standard error of the mean.
        se = float(pv.std(ddof=1) / np.sqrt(n_paths))
        return PriceResult(price=mean, std_error=se, n_paths=n_paths)
