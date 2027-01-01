"""Unit tests for :mod:`laskin.linalg._decompositions` (task 3.1)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import scipy.linalg
from numpy.typing import NDArray

from laskin import linalg
from laskin.diff import Gradient, variables
from laskin.errors import ConvergenceError, DimensionError, SingularMatrixError

RNG = np.random.default_rng(0)
A = RNG.standard_normal((4, 4))
SPD = A @ A.T + 4.0 * np.eye(4)
SYM = A + A.T


@pytest.mark.req("1.2")
def test_lu_reconstructs() -> None:
    r = linalg.lu(A)
    np.testing.assert_allclose(r.p @ r.l @ r.u, A, atol=1e-13)


@pytest.mark.req("1.2")
def test_qr_reconstructs_and_is_orthogonal() -> None:
    r = linalg.qr(A)
    np.testing.assert_allclose(r.q @ r.r, A, atol=1e-13)
    np.testing.assert_allclose(r.q.T @ r.q, np.eye(4), atol=1e-13)


@pytest.mark.req("1.2")
def test_qr_rectangular() -> None:
    m = RNG.standard_normal((5, 3))
    r = linalg.qr(m)
    assert r.q.shape == (5, 3)
    np.testing.assert_allclose(r.q @ r.r, m, atol=1e-13)


@pytest.mark.req("1.2")
def test_cholesky_lower_factor() -> None:
    lo = linalg.cholesky(SPD)
    np.testing.assert_allclose(lo @ lo.T, SPD, atol=1e-12)
    np.testing.assert_array_equal(lo, np.tril(lo))


@pytest.mark.req("1.4")
@pytest.mark.parametrize(
    "m",
    [
        np.array([[1.0, 2.0], [2.0, 1.0]]),  # indefinite
        np.zeros((3, 3)),
        np.array([[1.0, 1.0], [1.0, 1.0]]),  # semi-definite
        -np.eye(2),
    ],
)
def test_cholesky_not_positive_definite_raises(m: NDArray[np.float64]) -> None:
    with pytest.raises(SingularMatrixError):
        linalg.cholesky(m)


@pytest.mark.req("1.4")
def test_cholesky_nan_input_never_returns_nan() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        linalg.cholesky(np.array([[np.nan, 0.0], [0.0, 1.0]]))


@pytest.mark.req("1.2")
def test_svd_reconstructs() -> None:
    m = RNG.standard_normal((5, 3))
    r = linalg.svd(m)
    np.testing.assert_allclose(r.u @ np.diag(r.s) @ r.vh, m, atol=1e-13)
    assert np.all(np.diff(r.s) <= 0)


@pytest.mark.req("1.2")
def test_eigh_symmetric() -> None:
    r = linalg.eigh(SYM)
    np.testing.assert_allclose(SYM @ r.vectors, r.vectors * r.values, atol=1e-12)
    assert np.all(np.diff(r.values) >= 0)


@pytest.mark.req("1.2")
def test_eig_general_complex() -> None:
    rot = np.array([[0.0, -1.0], [1.0, 0.0]])
    r = linalg.eig(rot)
    np.testing.assert_allclose(np.sort_complex(r.values), [-1j, 1j], atol=1e-14)
    np.testing.assert_allclose(rot @ r.vectors, r.vectors * r.values, atol=1e-14)


@pytest.mark.req("1.2")
def test_schur_reconstructs() -> None:
    r = linalg.schur(A)
    np.testing.assert_allclose(r.z @ r.t @ r.z.T, A, atol=1e-12)


@pytest.mark.req("1.2")
def test_cond() -> None:
    assert linalg.cond(np.eye(3)) == pytest.approx(1.0)
    assert linalg.cond(A) == pytest.approx(np.linalg.cond(A))


@pytest.mark.req("1.2")
def test_cond_singular_is_inf() -> None:
    assert linalg.cond(np.zeros((2, 2))) == np.inf
    assert linalg.cond(np.array([[1.0, 1.0], [1.0, 1.0]])) > 1e15


@pytest.mark.req("1.2")
def test_expm() -> None:
    np.testing.assert_allclose(linalg.expm(np.zeros((3, 3))), np.eye(3))
    rot = np.array([[0.0, -1.0], [1.0, 0.0]]) * 0.5
    expected = np.array([[np.cos(0.5), -np.sin(0.5)], [np.sin(0.5), np.cos(0.5)]])
    np.testing.assert_allclose(linalg.expm(rot), expected, atol=1e-14)
    np.testing.assert_allclose(linalg.expm(A), scipy.linalg.expm(A))


@pytest.mark.req("1.2")
def test_is_psd() -> None:
    assert linalg.is_psd(SPD)
    assert linalg.is_psd(np.zeros((3, 3)))
    assert linalg.is_psd(np.array([[1.0, 1.0], [1.0, 1.0]]))  # semi-definite
    assert not linalg.is_psd(np.array([[1.0, 2.0], [2.0, 1.0]]))
    assert not linalg.is_psd(np.array([[1.0, 2.0], [0.0, 1.0]]))  # not symmetric


@pytest.mark.req("1.2")
def test_is_psd_tolerance() -> None:
    m = np.diag([1.0, -1e-6])
    assert not linalg.is_psd(m)
    assert linalg.is_psd(m, tol=1e-5)


@pytest.mark.req("1.2")
@pytest.mark.parametrize(
    "fn", [linalg.lu, linalg.qr, linalg.cholesky, linalg.svd, linalg.eigh, linalg.eig]
)
def test_non_finite_input_rejected(fn: object) -> None:
    bad = np.array([[1.0, np.inf], [0.0, 1.0]])
    with pytest.raises(ValueError, match="non-finite"):
        fn(bad)  # type: ignore[operator]


@pytest.mark.req("1.2")
@pytest.mark.parametrize(
    "fn", [linalg.cholesky, linalg.eigh, linalg.eig, linalg.schur, linalg.expm]
)
def test_square_required(fn: object) -> None:
    with pytest.raises(DimensionError):
        fn(np.ones((2, 3)))  # type: ignore[operator]


@pytest.mark.req("1.2")
def test_non_matrix_rejected() -> None:
    with pytest.raises(DimensionError):
        linalg.lu(np.ones(3))


@pytest.mark.req("1.2")
def test_derivative_types_raise_type_error() -> None:
    g = variables(np.array([1.0, 2.0]))
    assert isinstance(g, Gradient)
    m = g[0] * np.eye(2)
    for fn in (
        linalg.lu,
        linalg.qr,
        linalg.cholesky,
        linalg.svd,
        linalg.eigh,
        linalg.eig,
        linalg.schur,
        linalg.cond,
        linalg.expm,
        linalg.is_psd,
    ):
        with pytest.raises(TypeError):
            fn(m)


@pytest.mark.req("1.2")
def test_scipy_linalg_error_becomes_singular_matrix_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_a: object, **_k: object) -> None:
        raise np.linalg.LinAlgError("boom")

    monkeypatch.setattr(scipy.linalg, "qr", boom)
    with pytest.raises(SingularMatrixError):
        linalg.qr(A)


@pytest.mark.req("1.2")
def test_eig_failure_becomes_convergence_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_a: object, **_k: object) -> None:
        raise np.linalg.LinAlgError("did not converge")

    monkeypatch.setattr(scipy.linalg, "eig", boom)
    with pytest.raises(ConvergenceError):
        linalg.eig(A)


@pytest.mark.req("1.2")
def test_results_are_frozen_slots() -> None:
    for r in (linalg.lu(A), linalg.qr(A), linalg.svd(A), linalg.eigh(SYM), linalg.schur(A)):
        assert dataclasses.is_dataclass(r)
        assert not hasattr(r, "__dict__")
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(r, dataclasses.fields(r)[0].name, 1)
