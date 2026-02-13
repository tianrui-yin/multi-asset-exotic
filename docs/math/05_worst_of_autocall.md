# 5. Worst-of Phoenix Autocallable

A Phoenix autocallable structured product pays periodic conditional coupons and
is redeemed early when the worst-performing underlying breaches the autocall
barrier. If never autocalled, the principal at maturity is exposed to a knock-in
put on the worst-of basket.

## Notation

- $N$: notional (typically 1).
- $S_i(t)$: spot of asset $i$ at time $t$, with $S_i(0) > 0$.
- **Worst-of performance** at observation date $t_k$:
  $W_k = \min_{i} \frac{S_i(t_k)}{S_i(0)}.$
- Barriers (in performance space):
  - $B_{\text{AC}}$: autocall barrier (typically $1.0 = 100\%$),
  - $B_{\text{cpn}}$: coupon barrier (typically $0.7$),
  - $B_{\text{KI}}$: knock-in barrier (typically $0.5$).
- $c$: per-period coupon rate.
- $t_k = k \cdot T/N_{\text{obs}}$ for $k = 1, \dots, N_{\text{obs}}$ (uniform grid).

## Payoff schema (per path)

For $k = 1, \dots, N_{\text{obs}}$, if the path is still alive:

1. Update pending coupons: $p \mathrel{+}= 1$ (counter of missed coupons).
2. If $W_k \geq B_{\text{cpn}}$:
   - Pay $N \cdot c \cdot p$ at $t_k$.
   - Reset $p = 0$.
3. If $W_k \geq B_{\text{AC}}$:
   - Pay $N$ at $t_k$ (early redemption).
   - Path terminates.

At maturity $T = t_{N_{\text{obs}}}$, if not autocalled:

- **Basic phoenix**: $V_T = N$ if $W_{N_{\text{obs}}} \geq B_{\text{KI}}$, else $V_T = N \cdot W_{N_{\text{obs}}}$ (short put on the worst-of).
- **Twin-Win variant**: if $W_{N_{\text{obs}}} \geq B_{\text{KI}}$,
  $V_T = N \cdot (1 + |W_{N_{\text{obs}}} - 1|)$ (mirror upside), otherwise the basic put applies.

All cash flows are discounted by $e^{-r t}$ to the present.

## Risk decomposition (issuer's perspective)

From the issuer's perspective, the autocall is short to the investor:

$$\text{Short autocall}\; \approx\; \text{short coupon stream}\; +\; \text{short put on worst-of}\; +\; \text{short forward-style autocall option}.$$

- The **short worst-of put** at maturity is the dominant exposure: it is long correlation
  for the seller (high correlation $\Rightarrow$ less dispersion in the worst $\Rightarrow$ KI
  less often triggered).
- The **coupon stream** is short volatility on the worst-of: low realised vol keeps the
  worst above $B_{\text{cpn}}$.

Hence dealers typically **buy correlation** to hedge their short autocall book. This is the
mechanical link between worst-of autocallables and dispersion trades.

## Boundary reductions (used as tests)

| Setup | Resulting price |
|---|---|
| $B_{\text{AC}} = 0$ | Immediate redemption at $t_1$: $V = (N + N c) e^{-r t_1}$ |
| $B_{\text{AC}} \gg 1$, $B_{\text{KI}} = 0$, $c = 0$ | Zero-coupon bond: $V = N e^{-rT}$ |
| $B_{\text{AC}} \gg 1$, $B_{\text{KI}} \gg 1$ (always KI), $c = 0$ | $V = N e^{-rT} \mathbb{E}[\min_i S_i(T)/S_i(0)]$ |

Tested in `tests/test_autocall.py::TestBoundaryReductions`.

## Correlation sensitivity

For the **investor** (long the autocall), the price is increasing in correlation:

$$\frac{\partial V_{\text{autocall, investor}}}{\partial \rho} > 0.$$

When correlation rises:

- the worst-of distribution becomes less dispersed,
- autocall barriers trigger more often (early redemption value rises),
- KI puts are less likely to fire (terminal protection more valuable).

The issuer must therefore **buy correlation** (or sell vega on the worst-of) to hedge.

Tested in `tests/test_autocall.py::TestMultiAssetSensitivities::test_correlation_lowers_phoenix_price`.

## Memory coupon: pointwise dominance

The memory coupon mechanism (a missed coupon is accumulated and paid at the next trigger)
**pathwise dominates** the no-memory version: for every realised sample path, the total
coupon payout under memory is $\geq$ that under no memory. Hence the expected value also
dominates, which is verified in
`tests/test_autocall.py::TestCouponMechanics::test_memory_increases_value_vs_no_memory`.

## Twin-Win variant

The Twin-Win variant pays $N \cdot (1 + |W_T - 1|)$ when the worst-of finishes above the KI
barrier. This:

- adds a mirror upside payoff when $W_T < 1$ (the worst was down but not catastrophically),
- adds a regular call payoff when $W_T > 1$,
- preserves the KI put on the downside.

For any realised path, the Twin-Win payoff $\geq$ basic phoenix payoff, hence the Twin-Win
price is strictly higher. Tested in `tests/test_autocall.py::TestTwinWin`.
