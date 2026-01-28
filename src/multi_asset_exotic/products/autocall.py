"""Worst-of Phoenix Autocallable and Twin-Win variant.

Conventions
-----------
- All barriers are expressed as fractions of initial spots (performance space).
  The "worst-of performance" at observation k is min_i S_i(t_k) / S_i(0).
- The notional N is returned at the time of autocall (or at maturity if no
  autocall has been triggered).
- Coupons have memory by default: a missed coupon is paid out together with
  the next triggered coupon. Unpaid coupons left at maturity are lost.
- Phoenix Autocall payoff schema (per path):

    For k = 1 ... N_obs (observation date t_k):
      pending_coupons += 1
      if worst(t_k) >= coupon_barrier:
          pay notional * coupon_rate * pending_coupons (discounted to t_k)
          pending_coupons = 0
      if worst(t_k) >= autocall_barrier:
          pay notional (discounted to t_k)
          path terminates

    If never autocalled, at maturity T:
      if Twin-Win disabled:
          if worst(T) >= ki_barrier:  payoff = notional
          else:                       payoff = notional * worst(T)   (short put)
      if Twin-Win enabled:
          if worst(T) >= ki_barrier:
              payoff = notional * (1 + |worst(T) - 1|)
          else:
              payoff = notional * worst(T)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.market import MarketParams
from .base import Product


@dataclass(frozen=True)
class WorstOfPhoenixAutocall(Product):
    notional: float
    coupon_rate: float
    autocall_barrier: float
    coupon_barrier: float
    ki_barrier: float
    initial_spots: tuple[float, ...]
    observation_times: tuple[float, ...]
    """Observation dates in years, strictly increasing. The last one MUST equal
    the maturity ``T`` passed to the pricer.

    The MC pricer is expected to produce paths on a uniform grid of
    ``n_steps + 1`` nodes covering ``[0, T]``. Each observation date must fall
    exactly on a grid node; otherwise ``discounted_payoff`` raises ``ValueError``
    rather than silently rounding to a nearby node and mis-pricing every coupon.
    """
    twin_win: bool = False
    memory_coupon: bool = True

    needs_paths: bool = True

    def __post_init__(self) -> None:
        if not (0.0 <= self.ki_barrier <= self.coupon_barrier <= self.autocall_barrier):
            raise ValueError(
                "barriers must satisfy 0 <= ki_barrier <= coupon_barrier "
                "<= autocall_barrier"
            )
        if len(self.observation_times) == 0:
            raise ValueError("at least one observation date required")
        if any(t <= 0.0 for t in self.observation_times):
            raise ValueError("observation times must be > 0")
        times = np.asarray(self.observation_times)
        if (np.diff(times) <= 0).any():
            raise ValueError("observation_times must be strictly increasing")

    def _resolve_grid_indices(self, n_nodes: int, T: float) -> np.ndarray:
        """Return the integer grid indices matching each observation time.

        Raises if any observation date does not lie on the uniform grid
        {0, dt, 2 dt, ..., n_steps * dt = T} within numerical tolerance.
        """
        n_steps = n_nodes - 1
        dt = T / n_steps
        indices = []
        for t in self.observation_times:
            idx_float = t / dt
            idx = int(round(idx_float))
            if abs(idx * dt - t) > 1e-9 * max(T, 1.0):
                raise ValueError(
                    f"observation time {t} does not lie on the uniform grid "
                    f"(dt = T/n_steps = {dt}); choose n_steps so that every "
                    "observation date is a multiple of dt."
                )
            if idx <= 0 or idx > n_steps:
                raise ValueError(
                    f"observation time {t} maps to grid index {idx}, out of "
                    f"valid range [1, n_steps={n_steps}]"
                )
            indices.append(idx)
        # last observation must coincide with maturity
        if abs(self.observation_times[-1] - T) > 1e-9 * max(T, 1.0):
            raise ValueError(
                f"last observation time {self.observation_times[-1]} != "
                f"maturity {T}; the autocall structure requires the final "
                "observation to coincide with maturity"
            )
        return np.asarray(indices, dtype=int)

    def discounted_payoff(
        self,
        samples: np.ndarray,
        market: MarketParams,
        T: float,
    ) -> np.ndarray:
        if samples.ndim != 3:
            raise ValueError(
                f"WorstOfPhoenixAutocall needs full paths of shape "
                f"(n_paths, n_steps + 1, n_assets); got {samples.shape}"
            )
        n_paths, n_nodes, n_assets = samples.shape
        spots = np.asarray(self.initial_spots, dtype=float)
        if spots.size != n_assets:
            raise ValueError(
                f"initial_spots length {spots.size} does not match n_assets "
                f"{n_assets}"
            )

        obs_indices = self._resolve_grid_indices(n_nodes, T)
        obs_times = np.asarray(self.observation_times)

        perf = samples / spots
        worst = perf.min(axis=-1)  # (n_paths, n_nodes)

        r = market.risk_free
        pv = np.zeros(n_paths)
        active = np.ones(n_paths, dtype=bool)
        pending = np.zeros(n_paths)  # unpaid coupon count (memory)
        n_obs = len(obs_indices)

        for k, idx in enumerate(obs_indices):
            t_k = obs_times[k]
            df_k = np.exp(-r * t_k)
            w_k = worst[:, idx]
            is_last = (k == n_obs - 1)

            # coupon (with memory option)
            if self.memory_coupon:
                pending += 1.0
                trigger_cpn = active & (w_k >= self.coupon_barrier)
                pv[trigger_cpn] += (
                    df_k * self.notional * self.coupon_rate * pending[trigger_cpn]
                )
                pending[trigger_cpn] = 0.0
            else:
                trigger_cpn = active & (w_k >= self.coupon_barrier)
                pv[trigger_cpn] += df_k * self.notional * self.coupon_rate

            # autocall (notional returned)
            trigger_ac = active & (w_k >= self.autocall_barrier)
            pv[trigger_ac] += df_k * self.notional
            active = active & ~trigger_ac

            # final observation: settle outstanding paths
            if is_last:
                remaining = active.copy()
                if not self.twin_win:
                    no_ki = remaining & (w_k >= self.ki_barrier)
                    ki_hit = remaining & (w_k < self.ki_barrier)
                    pv[no_ki] += df_k * self.notional
                    pv[ki_hit] += df_k * self.notional * w_k[ki_hit]
                else:
                    no_ki = remaining & (w_k >= self.ki_barrier)
                    ki_hit = remaining & (w_k < self.ki_barrier)
                    pv[no_ki] += (
                        df_k * self.notional * (1.0 + np.abs(w_k[no_ki] - 1.0))
                    )
                    pv[ki_hit] += df_k * self.notional * w_k[ki_hit]
                active[:] = False

        return pv
