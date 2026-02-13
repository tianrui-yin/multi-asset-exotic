# 3. Quanto Option

## Setup

A "quanto" option pays the foreign-currency payoff $g(S^f(T))$ in domestic
currency at a fixed FX rate (often $1$ or a contractual notional). The
investor avoids currency translation risk but the issuer must hedge
against the *correlation* between $S^f$ and the FX rate $X$.

Notation:

- $S^f$: foreign-denominated asset price,
- $X$: FX rate (units of domestic per unit of foreign), with vol $\sigma_X$,
- $\sigma_S$: vol of $S^f$,
- $\rho_{SX}$: correlation between $W_S$ and $W_X$,
- $r_d, r_f$: domestic and foreign risk-free rates,
- $q$: dividend yield on $S^f$ (foreign).

## Dynamics under the foreign and domestic measures

Under the **foreign** risk-neutral measure $\mathbb{Q}^f$:

$$\frac{dS^f}{S^f} = (r_f - q)\,dt + \sigma_S\,dW_S^f,$$

and

$$\frac{dX}{X} = (r_d - r_f)\,dt + \sigma_X\,dW_X^f \quad\text{(no-arbitrage FX dynamics)}.$$

## Girsanov change of measure $\mathbb{Q}^f \to \mathbb{Q}^d$

The Radon-Nikodym derivative

$$\frac{d\mathbb{Q}^d}{d\mathbb{Q}^f}\bigg|_{\mathcal{F}_t}
  = \frac{X(t) e^{-r_d t}}{X(0) e^{-r_f t}}$$

induces the new Brownian motions

$$dW_S^d = dW_S^f - \rho_{SX}\sigma_X\,dt, \qquad dW_X^d = dW_X^f - \sigma_X\,dt.$$

Substituting into the $S^f$ dynamics:

$$\frac{dS^f}{S^f} = \big(r_f - q - \rho_{SX}\sigma_S\sigma_X\big)\,dt + \sigma_S\,dW_S^d.$$

The term $-\rho_{SX}\sigma_S\sigma_X$ is the **quanto drift adjustment**: it changes
sign with the FX correlation and is what causes a quanto call to be cheaper than
a vanilla foreign call when $\rho_{SX} > 0$.

## Closed-form quanto vanilla

Let $b^q = r_f - q - \rho_{SX}\sigma_S\sigma_X$ and $F^q = S^f(0)\,e^{b^q T}$.

$$d_1 = \frac{\ln(F^q/K) + \tfrac{1}{2}\sigma_S^2 T}{\sigma_S\sqrt{T}}, \quad
d_2 = d_1 - \sigma_S\sqrt{T}.$$

Quanto call (paid in domestic currency at fixed FX rate $\mathrm{fx}^*$):

$$V^{\text{quanto}}_{\text{call}} = \mathrm{fx}^*\, e^{-r_d T}\!\left[F^q\,\Phi(d_1) - K\,\Phi(d_2)\right].$$

This is implemented in `pricers.closed_form.quanto_call` and verified numerically
against MC on a two-asset $(S, X)$ system in `tests/test_quanto.py`.

## Construction of the MC market

To reuse the multi-asset GBM simulator for the quanto, we model $(S^f, X)$ as a
two-asset system under $\mathbb{Q}^d$ with risk-free rate $r_d$ and effective dividends:

| Asset | Effective dividend |
|---|---|
| $S^f$ | $q^{\text{eff}}_{S} = r_d - r_f + q + \rho_{SX}\sigma_S\sigma_X$ |
| $X$   | $q^{\text{eff}}_{X} = r_f$ |

so that $\mathbb{E}^{\mathbb{Q}^d}[S^f(T)] = S^f(0)\,e^{b^q T}$ and
$\mathbb{E}^{\mathbb{Q}^d}[X(T)] = X(0)\,e^{(r_d - r_f) T}$. This is implemented in
`products.quanto.build_quanto_market`.

## Sanity checks (implemented as tests)

- $\rho_{SX} = 0 \Rightarrow$ quanto call reduces to BS on $S^f$ with carry $b = r_f - q$.
- Monotonicity: $\rho_{SX} \uparrow \Rightarrow V^{\text{quanto}}_{\text{call}} \downarrow$.
- Put-call parity:
  $V_{\text{call}} - V_{\text{put}} = \mathrm{fx}^*\, e^{-r_d T}(F^q - K)$.
