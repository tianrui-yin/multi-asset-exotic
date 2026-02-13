# 1. Multi-Asset Geometric Brownian Motion

## Dynamics under the domestic risk-neutral measure $\mathbb{Q}$

For $n$ assets:

$$\frac{dS_i(t)}{S_i(t)} = (r - q_i)\,dt + \sigma_i\, dW_i(t), \qquad
\mathrm{d}\langle W_i, W_j\rangle_t = \rho_{ij}\, dt,$$

with $\rho_{ii} = 1$, $\rho_{ij} \in [-1, 1]$ and the matrix $\Sigma = (\rho_{ij})$ symmetric positive semi-definite.

The closed-form integration gives, conditional on $S_i(0)$:

$$S_i(T) = S_i(0)\,\exp\!\left[\left(r - q_i - \tfrac{1}{2}\sigma_i^2\right) T + \sigma_i\sqrt{T}\,Z_i\right],$$

where $(Z_1, \dots, Z_n)^\top \sim \mathcal{N}(0, \Sigma)$.

## Cholesky factorisation

Let $L$ be the lower-triangular Cholesky factor of $\Sigma$, $\Sigma = L L^\top$. Then sampling
$Z = L \, \varepsilon$ for $\varepsilon \sim \mathcal{N}(0, I_n)$ produces correlated standard normals.

```python
L = np.linalg.cholesky(correlation_matrix)
eps = rng.standard_normal((n_paths, n_assets))
Z = eps @ L.T          # shape (n_paths, n_assets)
```

For path simulation with $n$ time steps of size $\Delta t = T/n$:

$$\log S_i(t_{k+1}) = \log S_i(t_k) + \left(r - q_i - \tfrac{1}{2}\sigma_i^2\right)\Delta t + \sigma_i\sqrt{\Delta t}\,(L\varepsilon_k)_i.$$

## Numerical stability: PSD repair

Empirical correlation matrices can fail to be PSD due to noise. The **Higham (2002)** algorithm
computes the nearest correlation matrix (in Frobenius norm) by alternating projections:

1. Project onto the PSD cone: clip the negative eigenvalues to zero.
2. Project onto the unit-diagonal set: set the diagonal to 1.
3. Repeat with Dykstra correction until convergence.

Algorithm (Dykstra projection):

```text
Y = A
ΔS = 0
loop:
    R = Y - ΔS
    X = project_PSD(R)        # zero out negative eigenvalues
    ΔS = X - R                # Dykstra correction
    Y = project_unit_diag(X)  # set diag to 1
    stop if ||Y - X|| / ||Y|| < tol
```

This is implemented in `multi_asset_exotic.utils.psd.nearest_correlation_matrix`.

## Antithetic variates

For the second half of $n_{\text{paths}}$ we use $-\varepsilon$ in place of $\varepsilon$.
Because the GBM is invariant under $\varepsilon \to -\varepsilon$ only in distribution
(the log return is linear in $\varepsilon$), the antithetic variate reduces variance
for any payoff that is monotone in $\varepsilon$.

The MC standard error uses the **pooled sample standard deviation** divided by $\sqrt{n_{\text{paths}}}$,
which slightly overestimates the true SE when the antithetic pair is negatively correlated.

## Forward and martingale properties

Under $\mathbb{Q}$ the discounted asset $e^{-(r-q_i)t} S_i(t)$ is a martingale, hence

$$\mathbb{E}[S_i(T)] = S_i(0)\, e^{(r-q_i)T}.$$

Our tests check this property: see `tests/test_simulation.py::test_forward_with_rate_and_dividend`.
