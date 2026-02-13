# 4. Implied Correlation and Correlation Skew

## Definition

Given a market price for a basket option (or index option such as the SX5E), the
**implied correlation** $\rho^{\text{imp}}$ is the single constant correlation that,
under a multi-asset GBM with the constituents' volatilities, reproduces the
observed price.

We assume a one-parameter constant-correlation matrix

$$\Sigma(\rho) = \begin{pmatrix} 1 & \rho & \cdots & \rho \\
                                 \rho & 1 & \cdots & \rho \\
                                 \vdots & & \ddots & \vdots \\
                                 \rho & \rho & \cdots & 1 \end{pmatrix},$$

which is PSD iff $\rho \in [-1/(n-1), 1]$.

## Extraction by root finding

Let $V^{\text{MC}}(\rho)$ be the MC price of the basket option at correlation $\rho$.
Implied correlation solves

$$V^{\text{MC}}(\rho^{\text{imp}}) = V^{\text{market}}.$$

We use **Brent's method** on the residual $f(\rho) = V^{\text{MC}}(\rho) - V^{\text{market}}$:

- Bracket: $[\,-1/(n-1) + \varepsilon,\; 1 - \varepsilon\,]$.
- The same MC seed is held fixed across iterations: only the Cholesky factor changes,
  so $f$ is **smooth and monotone** in $\rho$, accelerating Brent convergence.

## Correlation skew

By definition, an option-pricing model with deterministic dependence (e.g. constant
correlation) gives **one** implied correlation per option. In practice, repeating the
extraction across strikes of a basket call produces a **correlation skew**:

$$\rho^{\text{imp}}(K).$$

A non-flat $\rho^{\text{imp}}(K)$ indicates the constant-correlation model is misspecified;
extreme strikes typically require $\rho^{\text{imp}} > 1$ to be matched, which is the model's
way of saying "tail dependence beyond Gaussian". This motivates richer specifications:
local correlation, t-copula, or stochastic correlation models.

## Implementation notes

- **PSD enforcement**: the constant-correlation matrix is built directly with the right
  off-diagonal value (no projection needed for $\rho \in (-1/(n-1), 1)$).
- **Bracket auto-tightening**: when the basket option price is below the lower bound or
  above the upper bound, Brent fails. The extractor raises a clear error.
- **Monotonicity**: empirically, dispersion-style baskets and weighted-sum baskets are
  monotone in $\rho$ within $(-1/(n-1), 1)$; this is required for Brent to be safe.

See `tests/test_implied_corr.py` for round-trip validation across 5 different true
correlations.
