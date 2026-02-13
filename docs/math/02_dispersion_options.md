# 2. Dispersion Options

## Payoff definitions

For $n$ assets at maturity $T$:

| Product | Payoff |
|---|---|
| Worst-of call | $\max(\min_i S_i(T) - K, 0)$ |
| Worst-of put  | $\max(K - \min_i S_i(T), 0)$ |
| Best-of call  | $\max(\max_i S_i(T) - K, 0)$ |
| Best-of put   | $\max(K - \max_i S_i(T), 0)$ |
| Rainbow / Margrabe (2-asset) | $\max(S_1(T) - S_2(T), 0)$ |
| Outperformance (2-asset) | $\max(S_1(T)/S_1(0) - S_2(T)/S_2(0), 0)$ |
| Individually Capped Basket Call (ICBC) | $\max\!\left(\sum_i w_i \min(S_i(T)/S_i(0), c_i) - K, 0\right)$ |

## Margrabe (1978) closed-form

For two assets with vols $\sigma_1, \sigma_2$, correlation $\rho$, dividends $q_1, q_2$:

$$\sigma^2 = \sigma_1^2 - 2\rho\sigma_1\sigma_2 + \sigma_2^2.$$

$$V_{\text{Margrabe}} = S_1 e^{-q_1 T} \Phi(d_+) - S_2 e^{-q_2 T} \Phi(d_-),$$

with
$$d_\pm = \frac{\ln(S_1/S_2) + (q_2 - q_1)T \pm \tfrac{1}{2}\sigma^2 T}{\sigma\sqrt{T}}.$$

The formula is independent of $r$ because the option is on the spread of forwards
(both legs discount by $e^{-rT}$).

## Stulz (1982) closed-form on min / max

Define
$$\sigma = \sqrt{\sigma_1^2 - 2\rho\sigma_1\sigma_2 + \sigma_2^2}, \quad
b_i = r - q_i.$$

$$d = \frac{\ln(S_1/S_2) + (b_1 - b_2 + \tfrac{1}{2}\sigma^2)T}{\sigma\sqrt{T}},$$
$$y_i = \frac{\ln(S_i/K) + (b_i + \tfrac{1}{2}\sigma_i^2)T}{\sigma_i\sqrt{T}}, \quad
\rho_i = \frac{\sigma_i - \rho\sigma_{3-i}}{\sigma}.$$

The price of a **call on the maximum** is

$$C^{\max}(K) = S_1 e^{-q_1 T}\, M_2(y_1, d; \rho_1)
             + S_2 e^{-q_2 T}\, M_2(y_2, -d + \sigma\sqrt{T}; \rho_2)
             - K e^{-rT}\!\left[1 - M_2(-y_1 + \sigma_1\sqrt{T}, -y_2 + \sigma_2\sqrt{T}; \rho)\right],$$

where $M_2(a, b; \rho)$ denotes the bivariate standard normal CDF with correlation $\rho$.

## Identity (call max + call min = vanillas)

For any two assets, every path satisfies

$$(\max(S_1, S_2) - K)^+ + (\min(S_1, S_2) - K)^+ = (S_1 - K)^+ + (S_2 - K)^+.$$

Taking discounted expectations:

$$C^{\max}(K) + C^{\min}(K) = C_{\text{BS}}(S_1, K) + C_{\text{BS}}(S_2, K). \qquad (\star)$$

The implementation derives $C^{\min}$ from $C^{\max}$ via $(\star)$ to avoid duplicate
closed-form complexity.

## Correlation sensitivity (dispersion vega)

- **Worst-of call $\to$ long correlation**: when assets are perfectly correlated, $\min_i S_i = $ the
  smallest *deterministic* image of one Gaussian -- the floor of the basket. When correlation drops,
  the worst is more often dragged down by the most volatile / unlucky asset, lowering payoff.
  Hence $\partial C^{\min}/\partial \rho > 0$.

- **Best-of call $\to$ short correlation**: symmetric argument, $\partial C^{\max}/\partial \rho < 0$.

- **Worst-of put $\to$ short correlation** and **Best-of put $\to$ long correlation** by the same
  reasoning applied to the put payoff.

This is verified numerically in `tests/test_risk.py::TestCorrelationVega`.

## Validation by 2D numerical integration

For any payoff $g(S_1, S_2)$, the option PV is

$$V = e^{-rT}\, \mathbb{E}^{\mathbb{Q}}[g(S_1(T), S_2(T))]
    = e^{-rT}\int_{\mathbb{R}^2}\! g(s_1, s_2)\,
        f_{S_1, S_2}(s_1, s_2)\, ds_1\, ds_2,$$

where $f$ is the bivariate lognormal density. Using the Cholesky change of variables
$z_1 = \varepsilon_1,\; z_2 = \rho\,\varepsilon_1 + \sqrt{1-\rho^2}\,w$ this reduces to an integral
of the standard normal density on $\mathbb{R}^2$, computed numerically with `scipy.integrate.dblquad`.
This is used as the ground-truth benchmark for the Stulz formulas in
`tests/test_closed_form.py::TestStulz`.
