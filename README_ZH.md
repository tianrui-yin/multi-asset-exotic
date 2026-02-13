# 多资产奇异期权与相关性建模

Python 面向对象的多资产期权定价库，聚焦于相关性建模：dispersion 期权、
worst-of Phoenix Autocallable、quanto 期权、隐含相关性提取，以及 Gaussian
copula 与 Student-t copula 的模型风险分析。

为索邦大学 M2 应用数学（建模方向）所做项目，作为 sell-side（structuring
quant / market risk / model validation）2026 alternance 申请的作品集。

---

## 主要模块

| 模块 | 内容 |
|---|---|
| `core/` | `MarketParams`、`AssetParams`、相关矩阵工具（PSD 检验、Cholesky 分解、Higham (2002) 最近相关矩阵）、多资产 GBM 模拟器（终端 + 路径，antithetic）。 |
| `pricers/closed_form` | Black-Scholes、Margrabe (1978)、Stulz (1982) min/max call/put、quanto vanilla。 |
| `pricers/mc` | 通用 `MCPricer` 及 `PriceResult`（价格、SE、95% IC）。 |
| `pricers/implied_corr` | Brent 法隐含相关性提取 + correlation skew 工具。 |
| `products/` | `WorstOfCall/Put`、`BestOfCall/Put`、`RainbowExchange`、`OutperformanceOption`、`IndividuallyCappedBasketCall`、`BasketCall`、`QuantoCall/Put`、`WorstOfPhoenixAutocall`（含 memory coupon 与 Twin-Win 变体）。 |
| `copula/` | `GaussianCopula`、`StudentTCopula`（含 tail dependence 公式）。 |
| `risk/` | Correlation vega、pairwise greeks、平行 stress test。 |

---

## 验证策略

每个 MC pricer 都对照独立基准验证：

- **Margrabe (1978)** closed-form
- **Stulz (1982)** closed-form（再用 2D 数值积分独立验证）
- **Quanto** closed-form（Girsanov 漂移调整）
- **隐含相关性 round-trip**：MC 价 → ρ → 反推 ρ
- **Autocall 边界退化**：ZCB / 立即赎回 / 永远 KI
- **Copula tail dependence** 经验 vs 理论

86 个 pytest 测试，全部通过。

---

## 作者

Tianrui YIN —— 索邦大学 M2 应用数学（建模方向），2026 sell-side
alternance 申请人。
