# Multi-Asset Exotic Options & Correlation Modeling

Pricing library (Python, OOP) for multi-asset exotic options with a focus on
correlation modeling: dispersion options, worst-of Phoenix autocallables,
quanto options, implied correlation extraction, and Gaussian vs Student-t
copula model-risk analysis.

Project written for a Master 2 in Financial Mathematics (Sorbonne Université),
as part of a portfolio targeting sell-side quant / structuring / model
validation roles.

---

## Features

| Module | Content |
|---|---|
| `core/` | `MarketParams`, `AssetParams`, correlation utilities (PSD check, Cholesky, Higham nearest correlation), multi-asset GBM simulator (terminal and full path, antithetic). |
| `pricers/closed_form` | Black-Scholes, Margrabe (1978), Stulz (1982) call/put on min/max, quanto vanilla. |
| `pricers/mc` | Generic `MCPricer` with `PriceResult` (price, SE, 95% CI). |
| `pricers/implied_corr` | Implied correlation extractor (Brent) + correlation-skew helper. |
| `products/` | `WorstOfCall/Put`, `BestOfCall/Put`, `RainbowExchange`, `OutperformanceOption`, `IndividuallyCappedBasketCall`, `BasketCall`, `PerformanceBasketCall`, `QuantoCall/Put`, `WorstOfPhoenixAutocall` (with memory coupon + Twin-Win variant). |
| `copula/` | `GaussianCopula`, `StudentTCopula` with tail-dependence formulas + `simulate_terminal_with_copula`. |
| `risk/` | `correlation_vega`, `pairwise_correlation_greeks`, `correlation_parallel_stress`. |

---

## Validation strategy

Every Monte Carlo pricer is validated against an independent benchmark:

| Product | Benchmark |
|---|---|
| Margrabe MC | Margrabe (1978) closed-form |
| Stulz formulas | 2D numerical integration of the bivariate lognormal density |
| Worst-of / Best-of MC (2-asset) | Stulz closed-form, within 4 standard errors |
| Quanto MC | Quanto closed-form (Girsanov drift adjustment) |
| ICBC MC | Degenerates to basket call as caps -> infinity |
| Worst-of Phoenix Autocall | Boundary reductions: ZCB limit, immediate-redemption limit, full-KI limit |
| Implied correlation | Round-trip: price -> rho -> recovered rho |
| Gaussian copula | Matches direct multi-asset GBM by construction |
| Student-t copula | Empirical tail dependence vs. theoretical formula |

86 tests, all passing.

---

## Repository layout

```
P11-multi-asset-exotic/
├── README.md
├── README_FR.md          # version française pour le CV
├── README_ZH.md          # Chinese version
├── requirements.txt
├── setup.py
├── pytest.ini
├── docs/math/            # derivations (Markdown / LaTeX)
├── src/multi_asset_exotic/
│   ├── core/             # market, correlation, simulation
│   ├── pricers/          # closed-form, MC, implied correlation
│   ├── products/         # dispersion, basket, quanto, autocall
│   ├── copula/           # Gaussian, Student-t
│   ├── risk/             # Greeks, stress
│   └── utils/            # PSD helpers (Higham 2002)
├── tests/                # 86 tests (pytest)
└── notebooks/            # demos
```

---

## Quick start

```bash
pip install -e .
pytest -q
```

```python
from multi_asset_exotic.core import (
    MarketParams, MultiAssetGBM, build_constant_correlation,
)
from multi_asset_exotic.pricers import MCPricer
from multi_asset_exotic.products import WorstOfPhoenixAutocall

# 5 underlyings, constant correlation 0.3
market = MarketParams.from_arrays(
    spots=[100.0] * 5,
    vols=[0.25] * 5,
    correlation=build_constant_correlation(5, 0.3),
    dividends=[0.02] * 5,
    risk_free=0.03,
)

product = WorstOfPhoenixAutocall(
    notional=1.0,
    coupon_rate=0.02,                                # 2% / quarter
    autocall_barrier=1.0,
    coupon_barrier=0.7,
    ki_barrier=0.5,
    initial_spots=tuple(market.spots),
    observation_times=tuple(0.25 * k for k in range(1, 13)),  # quarterly
    memory_coupon=True,
    twin_win=False,
)

sim = MultiAssetGBM(market, seed=42)
pricer = MCPricer(sim)
result = pricer.price(product, T=3.0, n_paths=200_000, n_steps=12)
print(result)
# PriceResult(price=0.96..., se=0.001..., 95% CI=[0.96..., 0.97...], n=200000)
```

---

## Mathematical background

See `docs/math/` for derivations of:

- the Girsanov change of measure leading to the quanto drift adjustment
  `-rho_SX * sigma_S * sigma_X`;
- the Margrabe (1978) exchange option formula;
- the Stulz (1982) formulas for two-asset call/put on min/max;
- the tail-dependence coefficient for the Student-t copula;
- the Higham (2002) Dykstra projection for the nearest correlation matrix.

---

## References

- Margrabe, W. (1978). *The Value of an Option to Exchange One Asset for Another.* Journal of Finance, 33(1).
- Stulz, R. (1982). *Options on the minimum or the maximum of two risky assets.* Journal of Financial Economics, 10(2).
- Higham, N. J. (2002). *Computing the nearest correlation matrix - a problem from finance.* IMA J. Numerical Analysis, 22.
- Bouzoubaa, M. & Osseiran, A. (2010). *Exotic Options and Hybrids.* Wiley.
- Haug, E. G. (2007). *The Complete Guide to Option Pricing Formulas.* 2nd ed., McGraw-Hill.

---

## Author

Tianrui YIN -- M2 Mathématiques Appliquées (parcours Mathématiques de la
modélisation), Sorbonne Université.
