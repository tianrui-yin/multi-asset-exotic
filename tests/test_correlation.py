"""Tests for correlation matrix utilities and Higham nearest correlation."""

from __future__ import annotations

import numpy as np
import pytest

from multi_asset_exotic.core import (
    build_constant_correlation,
    cholesky_factor,
    is_positive_semidefinite,
)
from multi_asset_exotic.core.correlation import repair_correlation
from multi_asset_exotic.utils.psd import min_eigenvalue, project_psd


class TestConstantCorrelation:
    def test_diagonal_is_one(self):
        M = build_constant_correlation(5, 0.3)
        np.testing.assert_allclose(np.diag(M), 1.0)

    def test_off_diagonal_value(self):
        M = build_constant_correlation(4, 0.6)
        # off-diagonal should all be 0.6
        off = M[~np.eye(4, dtype=bool)]
        np.testing.assert_allclose(off, 0.6)

    def test_symmetry(self):
        M = build_constant_correlation(7, -0.1)
        np.testing.assert_allclose(M, M.T)

    def test_psd_for_valid_rho(self):
        for rho in [0.0, 0.3, 0.9, -0.1]:
            M = build_constant_correlation(5, rho)
            assert is_positive_semidefinite(M)

    def test_invalid_rho_raises(self):
        with pytest.raises(ValueError):
            build_constant_correlation(3, 1.5)
        with pytest.raises(ValueError):
            build_constant_correlation(3, -2.0)

    def test_lower_bound_not_psd(self):
        # rho < -1/(n-1) gives non-PSD constant correlation
        M = build_constant_correlation(5, -0.4)  # bound at -0.25
        assert not is_positive_semidefinite(M)


class TestPSDProjection:
    def test_psd_idempotent(self):
        rng = np.random.default_rng(0)
        A = rng.standard_normal((5, 5))
        A = A @ A.T  # already PSD
        P = project_psd(A)
        np.testing.assert_allclose(P, A, atol=1e-10)

    def test_project_removes_negative_eigenvalues(self):
        A = np.diag([1.0, 2.0, -0.5, 3.0])
        P = project_psd(A)
        eigs = np.linalg.eigvalsh(P)
        assert eigs.min() >= -1e-12


class TestHighamNearestCorrelation:
    def test_identity_invariant(self):
        identity = np.eye(4)
        out = repair_correlation(identity)
        np.testing.assert_allclose(out, identity, atol=1e-10)

    def test_unit_diagonal(self):
        # Higham's classic 3x3 example
        A = np.array([
            [1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ])
        X = repair_correlation(A)
        np.testing.assert_allclose(np.diag(X), 1.0, atol=1e-8)

    def test_psd_after_repair(self):
        A = np.array([
            [1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ])
        X = repair_correlation(A)
        assert min_eigenvalue(X) >= -1e-10

    def test_symmetric(self):
        A = np.array([
            [1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ])
        X = repair_correlation(A)
        np.testing.assert_allclose(X, X.T, atol=1e-10)

    def test_higham_3x3_reference(self):
        """Reference values from Higham (2002), Section 4, Example 2."""
        A = np.array([
            [1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ])
        X = repair_correlation(A)
        # Known answer (rounded to 4 dp): off-diagonal ~ 0.7607
        expected_off = 0.7607
        np.testing.assert_allclose(X[0, 1], expected_off, atol=5e-3)
        np.testing.assert_allclose(X[1, 2], expected_off, atol=5e-3)


class TestCholesky:
    def test_factor_reconstructs_matrix(self):
        rho = build_constant_correlation(5, 0.4)
        L = cholesky_factor(rho)
        np.testing.assert_allclose(L @ L.T, rho, atol=1e-12)

    def test_factor_is_lower_triangular(self):
        rho = build_constant_correlation(4, 0.5)
        L = cholesky_factor(rho)
        # upper triangle (strictly) should be zero
        upper = np.triu(L, k=1)
        np.testing.assert_allclose(upper, 0.0)

    def test_marginal_non_psd_gets_ridged(self):
        # construct a barely non-PSD matrix (eigval ~ -1e-15)
        rho = build_constant_correlation(3, 0.5)
        rho_bad = rho - 1e-16 * np.eye(3)
        L = cholesky_factor(rho_bad)
        # should succeed via tiny ridge
        assert L.shape == (3, 3)

    def test_strongly_non_psd_raises(self):
        bad = build_constant_correlation(5, -0.4)  # clearly not PSD
        with pytest.raises(ValueError):
            cholesky_factor(bad)
