"""Positive semidefinite projections and Higham's nearest correlation matrix.

References
----------
Higham, N. J. (2002). "Computing the nearest correlation matrix - a problem
from finance." IMA J. of Numerical Analysis, 22, 329-343.
"""

from __future__ import annotations

import logging

import numpy as np

_logger = logging.getLogger(__name__)


def project_psd(A: np.ndarray) -> np.ndarray:
    """Project a symmetric matrix onto the cone of PSD matrices.

    Truncates negative eigenvalues to zero in the spectral decomposition.
    """
    A_sym = 0.5 * (A + A.T)
    eigvals, eigvecs = np.linalg.eigh(A_sym)
    eigvals_clipped = np.clip(eigvals, 0.0, None)
    return (eigvecs * eigvals_clipped) @ eigvecs.T


def _project_unit_diag(A: np.ndarray) -> np.ndarray:
    out = A.copy()
    np.fill_diagonal(out, 1.0)
    return out


def nearest_correlation_matrix(
    A: np.ndarray,
    max_iter: int = 200,
    tol: float = 1e-10,
    warn_threshold: float = 1e-3,
) -> np.ndarray:
    """Higham (2002) nearest correlation matrix via Dykstra alternating projection.

    Parameters
    ----------
    A : (n, n) symmetric matrix, possibly non-PSD or with non-unit diagonal.
    max_iter : maximum Dykstra iterations.
    tol : convergence tolerance on relative Frobenius distance between iterates.
    warn_threshold : if the relative Frobenius adjustment ``||X-A||_F / ||A||_F``
        exceeds this value, a warning is logged. A large adjustment indicates
        that the input was far from being a valid correlation matrix and that
        the returned ``X`` differs materially from ``A``.

    Returns
    -------
    X : (n, n) nearest symmetric PSD matrix with unit diagonal.
    """
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"A must be square, got shape {A.shape}")
    n = A.shape[0]

    A_sym = 0.5 * (A + A.T)
    min_eig_in = min_eigenvalue(A_sym)
    Y = A_sym
    dS = np.zeros((n, n))
    X_prev = Y.copy()
    converged_iters: int | None = None
    last_rel_step = float("inf")

    for k in range(max_iter):
        R = Y - dS
        X = project_psd(R)
        dS = X - R
        Y = _project_unit_diag(X)

        diff = float(np.linalg.norm(Y - X_prev, ord="fro"))
        denom = max(float(np.linalg.norm(Y, ord="fro")), 1e-15)
        last_rel_step = diff / denom
        if last_rel_step < tol:
            converged_iters = k + 1
            break
        X_prev = Y.copy()

    if converged_iters is None:
        _logger.warning(
            "nearest_correlation_matrix: hit max_iter=%d without converging "
            "(last relative step %.2e > tol %.2e).",
            max_iter, last_rel_step, tol,
        )

    adjustment = float(np.linalg.norm(Y - A_sym, ord="fro"))
    base = max(float(np.linalg.norm(A_sym, ord="fro")), 1e-15)
    rel_adjustment = adjustment / base
    if rel_adjustment > warn_threshold:
        _logger.warning(
            "nearest_correlation_matrix: large adjustment "
            "(||X - A||_F / ||A||_F = %.3e, min eig of A = %.3e). "
            "Returned matrix differs materially from input.",
            rel_adjustment, min_eig_in,
        )
    return Y


def min_eigenvalue(A: np.ndarray) -> float:
    """Smallest eigenvalue of a symmetric matrix (for PSD diagnostics)."""
    A_sym = 0.5 * (A + A.T)
    return float(np.linalg.eigvalsh(A_sym).min())
