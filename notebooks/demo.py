"""End-to-end demo: prices every product family, validates against closed form,
extracts implied correlation, runs Gaussian vs Student-t copula model risk,
and computes correlation Greeks for a worst-of autocallable.

Run from the repo root:
    python notebooks/demo.py
"""

from __future__ import annotations

import math

import numpy as np

from multi_asset_exotic.copula import (
    ClaytonCopula,
    GaussianCopula,
    StudentTCopula,
)
from multi_asset_exotic.core import (
    MarketParams,
    MultiAssetGBM,
    build_constant_correlation,
    simulate_terminal_with_copula,
)
from multi_asset_exotic.pricers import (
    MCPricer,
    correlation_skew,
    margrabe_price,
    quanto_call,
    stulz_call_max,
    stulz_call_min,
)
from multi_asset_exotic.products import (
    BasketCall,
    BestOfCall,
    BestOfPut,
    IndividuallyCappedBasketCall,
    OutperformanceOption,
    QuantoCall,
    RainbowExchange,
    WorstOfCall,
    WorstOfPhoenixAutocall,
    WorstOfPut,
    build_quanto_market,
)
from multi_asset_exotic.risk import (
    correlation_parallel_stress,
    correlation_vega,
    pairwise_correlation_greeks,
)


SEPARATOR = "-" * 70


def banner(title: str) -> None:
    print()
    print(SEPARATOR)
    print(f"  {title}")
    print(SEPARATOR)


def fmt_price(label: str, price: float, target: float | None = None,
              se: float | None = None) -> str:
    base = f"  {label:<40s} = {price:>10.5f}"
    if se is not None:
        base += f"  (SE {se:.5f})"
    if target is not None:
        diff = price - target
        base += f"  | CF {target:.5f}  | diff {diff:+.4e}"
    return base


# ---------------------------------------------------------------------------
# 1. Two-asset benchmark: Margrabe + Stulz vs MC
# ---------------------------------------------------------------------------

def demo_two_asset_benchmarks() -> None:
    banner("1. 2-asset closed-form vs MC")

    mkt = MarketParams.from_arrays(
        spots=[100.0, 110.0],
        vols=[0.25, 0.30],
        correlation=np.array([[1.0, 0.4], [0.4, 1.0]]),
        dividends=[0.01, 0.02],
        risk_free=0.03,
    )
    sim = MultiAssetGBM(mkt, seed=20260516)
    pricer = MCPricer(sim)
    T, K = 1.0, 105.0

    res = pricer.price(WorstOfCall(strike=K), T=T, n_paths=500_000)
    cf = stulz_call_min(S1=100.0, S2=110.0, sigma1=0.25, sigma2=0.30, rho=0.4,
                       q1=0.01, q2=0.02, r=0.03, K=K, T=T)
    print(fmt_price("Worst-of call (K=105)", res.price, cf, res.std_error))

    res = pricer.price(BestOfCall(strike=K), T=T, n_paths=500_000)
    cf = stulz_call_max(S1=100.0, S2=110.0, sigma1=0.25, sigma2=0.30, rho=0.4,
                       q1=0.01, q2=0.02, r=0.03, K=K, T=T)
    print(fmt_price("Best-of call (K=105)", res.price, cf, res.std_error))

    res = pricer.price(RainbowExchange(long_index=0, short_index=1),
                       T=T, n_paths=500_000)
    cf = margrabe_price(S1=100.0, S2=110.0, sigma1=0.25, sigma2=0.30, rho=0.4,
                       q1=0.01, q2=0.02, T=T)
    print(fmt_price("Rainbow / Margrabe", res.price, cf, res.std_error))

    res = pricer.price(OutperformanceOption(long_index=0, short_index=1,
                                            initial_long=100.0, initial_short=110.0),
                       T=T, n_paths=500_000)
    print(fmt_price("Outperformance option", res.price, se=res.std_error))


# ---------------------------------------------------------------------------
# 2. 5-asset dispersion menu
# ---------------------------------------------------------------------------

def demo_five_asset_menu() -> None:
    banner("2. 5-asset dispersion menu")

    n = 5
    rho = 0.3
    mkt = MarketParams.from_arrays(
        spots=[100.0] * n,
        vols=[0.25] * n,
        correlation=build_constant_correlation(n, rho),
        dividends=[0.02] * n,
        risk_free=0.03,
    )
    sim = MultiAssetGBM(mkt, seed=42)
    pricer = MCPricer(sim)
    T, K = 1.0, 100.0
    n_paths = 300_000

    res = pricer.price(WorstOfCall(strike=K), T=T, n_paths=n_paths)
    print(fmt_price("Worst-of call (5 assets)", res.price, se=res.std_error))
    res = pricer.price(BestOfCall(strike=K), T=T, n_paths=n_paths)
    print(fmt_price("Best-of call (5 assets)", res.price, se=res.std_error))
    res = pricer.price(WorstOfPut(strike=K), T=T, n_paths=n_paths)
    print(fmt_price("Worst-of put (5 assets)", res.price, se=res.std_error))
    res = pricer.price(BestOfPut(strike=K), T=T, n_paths=n_paths)
    print(fmt_price("Best-of put (5 assets)", res.price, se=res.std_error))
    res = pricer.price(
        IndividuallyCappedBasketCall(
            weights=(0.2,) * 5, caps=(1.4,) * 5,
            initial_spots=(100.0,) * 5, strike=1.0,
        ),
        T=T, n_paths=n_paths,
    )
    print(fmt_price("ICBC (basket of 5, cap 140%)", res.price, se=res.std_error))


# ---------------------------------------------------------------------------
# 3. Quanto MC vs closed-form
# ---------------------------------------------------------------------------

def demo_quanto() -> None:
    banner("3. Quanto vanilla MC vs closed-form")

    params = dict(S0=100.0, X0=1.10, sigma_S=0.22, sigma_X=0.10,
                  rho_SX=0.3, r_d=0.04, r_f=0.02, q=0.01, K=100.0, T=1.0)
    mkt = build_quanto_market(
        S0=params["S0"], X0=params["X0"],
        sigma_S=params["sigma_S"], sigma_X=params["sigma_X"], rho_SX=params["rho_SX"],
        r_d=params["r_d"], r_f=params["r_f"], q=params["q"],
    )
    sim = MultiAssetGBM(mkt, seed=99)
    pricer = MCPricer(sim)
    res = pricer.price(QuantoCall(strike=params["K"]), T=params["T"], n_paths=500_000)
    cf = quanto_call(
        S=params["S0"], K=params["K"], r_d=params["r_d"], r_f=params["r_f"],
        q=params["q"], sigma_S=params["sigma_S"], sigma_X=params["sigma_X"],
        rho_SX=params["rho_SX"], T=params["T"],
    )
    print(fmt_price("Quanto call (rho_SX=0.3)", res.price, cf, res.std_error))


# ---------------------------------------------------------------------------
# 4. Implied correlation and correlation skew
# ---------------------------------------------------------------------------

def demo_implied_correlation() -> None:
    banner("4. Implied correlation extraction")

    n = 5
    rho_true = 0.4
    base = MarketParams.from_arrays(
        spots=[100.0] * n,
        vols=[0.25] * n,
        correlation=build_constant_correlation(n, rho_true),
        dividends=[0.02] * n,
        risk_free=0.03,
    )
    weights = (0.2,) * 5
    strikes = [85.0, 95.0, 100.0, 105.0, 115.0]
    prices: dict[float, float] = {}
    for K in strikes:
        sim = MultiAssetGBM(base, seed=2024)
        prod = BasketCall(weights=weights, strike=K)
        prices[K] = MCPricer(sim).price(prod, T=1.0, n_paths=100_000).price

    skew = correlation_skew(
        product_factory=lambda K: BasketCall(weights=weights, strike=K),
        base_market=base,
        market_prices=prices,
        T=1.0,
        n_paths=100_000,
        seed=2024,
    )
    print(f"  True correlation rho = {rho_true:.2f}")
    for K in strikes:
        print(f"  K = {K:>7.2f}   price = {prices[K]:>8.4f}   "
              f"rho_imp = {skew[K]:.4f}")


# ---------------------------------------------------------------------------
# 5. Worst-of Phoenix autocall
# ---------------------------------------------------------------------------

def demo_autocall() -> None:
    banner("5. Worst-of Phoenix Autocallable")

    n = 5
    mkt = MarketParams.from_arrays(
        spots=[100.0] * n,
        vols=[0.25] * n,
        correlation=build_constant_correlation(n, 0.3),
        dividends=[0.02] * n,
        risk_free=0.03,
    )
    T = 3.0
    n_obs = 12
    dt = T / n_obs

    base_kw = dict(
        notional=1.0, coupon_rate=0.02,
        autocall_barrier=1.0, coupon_barrier=0.7, ki_barrier=0.5,
        initial_spots=tuple(mkt.spots),
        observation_times=tuple((k + 1) * dt for k in range(n_obs)),
    )

    sim = MultiAssetGBM(mkt, seed=42)
    res = MCPricer(sim).price(
        WorstOfPhoenixAutocall(**base_kw, memory_coupon=True, twin_win=False),
        T=T, n_paths=200_000, n_steps=n_obs,
    )
    print(fmt_price("Phoenix (memory)", res.price, se=res.std_error))

    sim = MultiAssetGBM(mkt, seed=42)
    res = MCPricer(sim).price(
        WorstOfPhoenixAutocall(**base_kw, memory_coupon=False, twin_win=False),
        T=T, n_paths=200_000, n_steps=n_obs,
    )
    print(fmt_price("Phoenix (no memory)", res.price, se=res.std_error))

    sim = MultiAssetGBM(mkt, seed=42)
    res = MCPricer(sim).price(
        WorstOfPhoenixAutocall(**base_kw, memory_coupon=True, twin_win=True),
        T=T, n_paths=200_000, n_steps=n_obs,
    )
    print(fmt_price("Phoenix Twin-Win", res.price, se=res.std_error))


# ---------------------------------------------------------------------------
# 6. Correlation Greeks and stress
# ---------------------------------------------------------------------------

def demo_risk() -> None:
    banner("6. Correlation Greeks and stress test")

    n = 5
    mkt = MarketParams.from_arrays(
        spots=[100.0] * n,
        vols=[0.25] * n,
        correlation=build_constant_correlation(n, 0.3),
        dividends=[0.02] * n,
        risk_free=0.03,
    )

    def price_fn_woc(market: MarketParams) -> float:
        sim = MultiAssetGBM(market, seed=42)
        prod = WorstOfCall(strike=100.0)
        return MCPricer(sim).price(prod, T=1.0, n_paths=80_000).price

    vega_woc = correlation_vega(price_fn_woc, mkt, bump_size=0.05)
    print(f"  Worst-of call correlation vega  = {vega_woc:+.5f}  (long correlation)")

    def price_fn_boc(market: MarketParams) -> float:
        sim = MultiAssetGBM(market, seed=42)
        prod = BestOfCall(strike=100.0)
        return MCPricer(sim).price(prod, T=1.0, n_paths=80_000).price

    vega_boc = correlation_vega(price_fn_boc, mkt, bump_size=0.05)
    print(f"  Best-of call correlation vega   = {vega_boc:+.5f}  (short correlation)")

    print()
    print("  Parallel correlation stress (worst-of call, K=100, T=1y):")
    stress = correlation_parallel_stress(price_fn_woc, mkt,
                                         shifts=[-0.2, -0.1, 0.0, 0.1, 0.2])
    for shift, price in sorted(stress.items()):
        print(f"    rho shift {shift:+.2f}   price {price:.5f}")

    # pairwise greeks on 3-asset market for compactness
    mkt3 = MarketParams.from_arrays(
        spots=[100.0] * 3, vols=[0.25] * 3,
        correlation=build_constant_correlation(3, 0.3),
        dividends=[0.02] * 3, risk_free=0.03,
    )

    def price_fn_woc3(market: MarketParams) -> float:
        sim = MultiAssetGBM(market, seed=7)
        return MCPricer(sim).price(WorstOfCall(strike=100.0),
                                   T=1.0, n_paths=60_000).price

    G = pairwise_correlation_greeks(price_fn_woc3, mkt3, bump_size=0.05)
    print()
    print("  Pairwise correlation Greeks (3-asset worst-of call):")
    with np.printoptions(precision=5, suppress=True):
        print("  ", str(G).replace("\n", "\n   "))


# ---------------------------------------------------------------------------
# 7. Copula model risk: Gaussian vs Student-t vs Clayton
# ---------------------------------------------------------------------------

def demo_copula_model_risk() -> None:
    banner("7. Copula model risk: Gaussian vs Student-t vs Clayton")

    n = 5
    rho = 0.3
    mkt = MarketParams.from_arrays(
        spots=[100.0] * n,
        vols=[0.25] * n,
        correlation=build_constant_correlation(n, rho),
        dividends=[0.02] * n,
        risk_free=0.03,
    )
    T, n_paths = 2.0, 300_000

    def price_payoff(copula, payoff_fn, seed=2025) -> tuple[float, float]:
        S = simulate_terminal_with_copula(mkt, copula, T, n_paths, seed=seed)
        pv = math.exp(-mkt.risk_free * T) * payoff_fn(S)
        return float(pv.mean()), float(pv.std(ddof=1) / math.sqrt(n_paths))

    gauss = GaussianCopula(mkt.correlation)
    t_cop = StudentTCopula(mkt.correlation, nu=4.0)
    clayton = ClaytonCopula(dim=n, theta=2.0)  # lambda_L = 2^{-0.5} ~ 0.707

    def woc(S: np.ndarray) -> np.ndarray:
        return np.maximum(S.min(axis=1) - 130.0, 0.0)

    def bop(S: np.ndarray) -> np.ndarray:
        return np.maximum(80.0 - S.max(axis=1), 0.0)

    def boc(S: np.ndarray) -> np.ndarray:
        return np.maximum(S.max(axis=1) - 130.0, 0.0)

    def wop(S: np.ndarray) -> np.ndarray:
        return np.maximum(80.0 - S.min(axis=1), 0.0)

    payoffs = {
        "Worst-of call (K=130)": woc,   # needs all up:  upper tail dep helps
        "Best-of put  (K=80)":   bop,   # needs all down: lower tail dep helps
        "Best-of call (K=130)":  boc,   # needs any up:  upper tail dep hurts
        "Worst-of put (K=80)":   wop,   # needs any down: lower tail dep hurts
    }

    print(f"  {'product':<24s}  {'Gauss':>9s}  {'t (nu=4)':>10s}  "
          f"{'Clayton(2)':>11s}  {'t/G':>7s}  {'C/G':>7s}")
    for label, fn in payoffs.items():
        p_g, _ = price_payoff(gauss, fn)
        p_t, _ = price_payoff(t_cop, fn)
        p_c, _ = price_payoff(clayton, fn)
        rel_t = (p_t - p_g) / max(p_g, 1e-9)
        rel_c = (p_c - p_g) / max(p_g, 1e-9)
        print(f"  {label:<24s}  {p_g:>9.5f}  {p_t:>10.5f}  {p_c:>11.5f}  "
              f"{rel_t:>+6.1%}  {rel_c:>+6.1%}")

    print()
    print("  Theoretical bivariate tail dependence:")
    print(f"    Gaussian (rho={rho:.2f})       :  lambda_L = "
          f"{gauss.tail_dependence_lower():.4f}, lambda_U = "
          f"{gauss.tail_dependence_upper():.4f}")
    print(f"    Student-t (nu=4, rho={rho:.2f}) :  lambda_L = "
          f"{t_cop.tail_dependence_lower():.4f}, lambda_U = "
          f"{t_cop.tail_dependence_lower():.4f}  (symmetric)")
    print(f"    Clayton (theta=2)            :  lambda_L = "
          f"{clayton.tail_dependence_lower():.4f}, lambda_U = "
          f"{clayton.tail_dependence_upper():.4f}  (asymmetric)")
    print(f"    Clayton Kendall tau          :  tau      = "
          f"{clayton.kendall_tau():.4f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("Multi-asset Exotic Options & Correlation Modeling - demo run")
    demo_two_asset_benchmarks()
    demo_five_asset_menu()
    demo_quanto()
    demo_implied_correlation()
    demo_autocall()
    demo_risk()
    demo_copula_model_risk()
    print()
    print(SEPARATOR)
    print("  Demo done.")
    print(SEPARATOR)


if __name__ == "__main__":
    main()
