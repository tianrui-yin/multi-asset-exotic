"""Correlation matrix utilities: construction, PSD check, Cholesky factor."""

from __future__ import annotations

import logging

import numpy as np

from ..utils.psd import min_eigenvalue, nearest_correlation_matrix

_logger = logging.getLogger(__name__)

CHOLESKY_RIDGE_TOLERANCE = 1e-8
"""Maximum negative eigenvalue magnitude that ``cholesky_factor`` will accept
via a tiny ridge correction. Larger violations are rejected and the caller is
forced to call ``nearest_correlation_matrix`` (or ``repair_correlation``)
explicitly."""


def build_constant_correlation(n: int, rho: float) -> np.ndarray:
    """Build a constant-off-diagonal correlation matrix.

    The matrix has 1 on the diagonal and rho elsewhere. PSD iff
    rho >= -1/(n-1) and rho <= 1.
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if not -1.0 <= rho <= 1.0:
        raise ValueError(f"rho must be in [-1, 1], got {rho}")
    M = np.full((n, n), rho, dtype=float)
    np.fill_diagonal(M, 1.0)
    return M


def is_positive_semidefinite(A: np.ndarray, tol: float = -1e-10) -> bool:
    """Return True iff A is symmetric and has all eigenvalues >= tol."""
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        return False
    if not np.allclose(A, A.T, atol=1e-10):
        return False
    return min_eigenvalue(A) >= tol


def cholesky_factor(rho: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Lower-triangular Cholesky factor L such that rho = L @ L.T.

    Accepts only matrices that are already PSD or have a *marginal* PSD
    violation (smallest eigenvalue >= -CHOLESKY_RIDGE_TOLERANCE). In that
    case a tiny ridge of ``eps`` is added and a warning is logged so the
    caller knows the factor is for a slightly perturbed matrix. Larger
    violations raise ``ValueError`` so callers cannot silently price under
    a different correlation than the one they passed in.
    """
    rho = np.asarray(rho, dtype=float)
    try:
        return np.linalg.cholesky(rho)
    except np.linalg.LinAlgError:
        pass

    min_eig = min_eigenvalue(rho)
    if min_eig < -CHOLESKY_RIDGE_TOLERANCE:
        raise ValueError(
            f"matrix is not numerically PSD (min eigenvalue {min_eig:.3e}); "
            f"run nearest_correlation_matrix(...) before cholesky_factor(...)"
        )
    ridged = rho + eps * np.eye(rho.shape[0])
    try:
        L = np.linalg.cholesky(ridged)
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            f"marginal PSD violation (min eigenvalue {min_eig:.3e}) could not "
            f"be fixed by ridge {eps}; run nearest_correlation_matrix(...)"
        ) from exc
    _logger.warning(
        "cholesky_factor: applied ridge %.2e to a marginally non-PSD matrix "
        "(min eigenvalue %.3e). The returned factor corresponds to "
        "rho + eps*I, not rho exactly.",
        eps, min_eig,
    )
    return L


def repair_correlation(rho: np.ndarray, max_iter: int = 200) -> np.ndarray:
    """Project a (possibly invalid) candidate matrix onto the correlation set."""
    return nearest_correlation_matrix(rho, max_iter=max_iter)
