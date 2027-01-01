"""Matrix decompositions and related functions.

Thin, typed wrappers over :mod:`scipy.linalg`. SciPy failures are converted to
Laskin errors: a ``LinAlgError`` from a factorization of a singular or
indefinite matrix becomes :class:`~laskin.errors.SingularMatrixError`, and a
``LinAlgError`` from an iterative eigenvalue or SVD routine becomes
:class:`~laskin.errors.ConvergenceError`. Derivative types are not supported
here and raise :class:`TypeError`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.linalg as sla
from numpy.typing import ArrayLike, NDArray

from laskin.diff import Gradient, Hessian
from laskin.errors import ConvergenceError, DimensionError, SingularMatrixError

__all__ = [
    "EigenResult",
    "LUResult",
    "QRResult",
    "SVDResult",
    "SchurResult",
    "cholesky",
    "cond",
    "eig",
    "eigh",
    "expm",
    "is_psd",
    "lu",
    "qr",
    "schur",
    "svd",
]

Matrix = NDArray[Any]


@dataclass(frozen=True, slots=True)
class LUResult:
    """``a = p @ l @ u`` with ``l`` unit lower triangular and ``u`` upper triangular."""

    p: Matrix
    l: Matrix  # noqa: E741
    u: Matrix


@dataclass(frozen=True, slots=True)
class QRResult:
    """Economy QR: ``a = q @ r`` with orthonormal columns in ``q``."""

    q: Matrix
    r: Matrix


@dataclass(frozen=True, slots=True)
class SVDResult:
    """Economy SVD: ``a = u @ diag(s) @ vh``, ``s`` sorted in descending order."""

    u: Matrix
    s: NDArray[np.float64]
    vh: Matrix


@dataclass(frozen=True, slots=True)
class EigenResult:
    """Eigenvalues and eigenvectors (columns): ``a @ vectors = vectors * values``."""

    values: NDArray[Any]
    vectors: Matrix


@dataclass(frozen=True, slots=True)
class SchurResult:
    """Schur form: ``a = z @ t @ z.conj().T``."""

    t: Matrix
    z: Matrix


def _matrix(a: ArrayLike, name: str, *, square: bool = False) -> Matrix:
    """Validate ``a`` as a finite real or complex 2-D array."""
    if isinstance(a, Gradient | Hessian):
        raise TypeError(f"{name} does not accept derivative types")
    arr = np.asarray(a)
    if arr.dtype.kind not in "fc":
        arr = arr.astype(np.float64)
    if arr.ndim != 2:
        raise DimensionError((-1, -1), arr.shape, context=name)
    if square and arr.shape[0] != arr.shape[1]:
        raise DimensionError((arr.shape[0], arr.shape[0]), arr.shape, context=name)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name}: matrix contains non-finite values")
    return arr


def _singular(name: str, exc: np.linalg.LinAlgError) -> SingularMatrixError:
    return SingularMatrixError(f"{name} failed: {exc}")


def _no_convergence(name: str, exc: np.linalg.LinAlgError) -> ConvergenceError:
    return ConvergenceError(f"{name} failed: {exc}", best_estimate=None, iterations=0)


def lu(a: ArrayLike) -> LUResult:
    """LU decomposition with partial pivoting. A singular ``a`` is factorized normally."""
    m = _matrix(a, "lu")
    try:
        p, lo, up = sla.lu(m, check_finite=False)
    except np.linalg.LinAlgError as exc:
        raise _singular("lu", exc) from exc
    return LUResult(p=p, l=lo, u=up)


def qr(a: ArrayLike) -> QRResult:
    """Economy QR decomposition."""
    m = _matrix(a, "qr")
    try:
        q, r = sla.qr(m, mode="economic", check_finite=False)
    except np.linalg.LinAlgError as exc:
        raise _singular("qr", exc) from exc
    return QRResult(q=q, r=r)


def cholesky(a: ArrayLike) -> Matrix:
    """Lower Cholesky factor ``L`` with ``a = L @ L.conj().T``.

    Only the lower triangle of ``a`` is read. Raises
    :class:`~laskin.errors.SingularMatrixError` unless ``a`` is positive definite;
    a NaN result is never returned.
    """
    m = _matrix(a, "cholesky", square=True)
    try:
        lo = sla.cholesky(m, lower=True, check_finite=False)
    except np.linalg.LinAlgError as exc:
        raise SingularMatrixError(
            f"cholesky failed: matrix is not positive definite ({exc})"
        ) from exc
    if not np.all(np.isfinite(lo)):
        raise SingularMatrixError("cholesky failed: matrix is not positive definite")
    return lo


def svd(a: ArrayLike) -> SVDResult:
    """Economy singular value decomposition."""
    m = _matrix(a, "svd")
    try:
        u, s, vh = sla.svd(m, full_matrices=False, check_finite=False)
    except np.linalg.LinAlgError as exc:
        raise _no_convergence("svd", exc) from exc
    return SVDResult(u=u, s=s, vh=vh)


def eigh(a: ArrayLike) -> EigenResult:
    """Eigen-decomposition of a symmetric or Hermitian matrix, eigenvalues ascending.

    Only the lower triangle of ``a`` is read.
    """
    m = _matrix(a, "eigh", square=True)
    try:
        w, v = sla.eigh(m, check_finite=False)
    except np.linalg.LinAlgError as exc:
        raise _no_convergence("eigh", exc) from exc
    return EigenResult(values=w, vectors=v)


def eig(a: ArrayLike) -> EigenResult:
    """Eigen-decomposition of a general square matrix. Values may be complex."""
    m = _matrix(a, "eig", square=True)
    try:
        w, v = sla.eig(m, check_finite=False)
    except np.linalg.LinAlgError as exc:
        raise _no_convergence("eig", exc) from exc
    return EigenResult(values=w, vectors=v)


def schur(a: ArrayLike) -> SchurResult:
    """Real Schur decomposition for real input, complex Schur for complex input."""
    m = _matrix(a, "schur", square=True)
    try:
        t, z = sla.schur(m, check_finite=False)
    except np.linalg.LinAlgError as exc:
        raise _no_convergence("schur", exc) from exc
    return SchurResult(t=t, z=z)


def cond(a: ArrayLike) -> float:
    """2-norm condition number. Returns ``inf`` when ``a`` is exactly rank deficient."""
    m = _matrix(a, "cond")
    try:
        s = sla.svdvals(m, check_finite=False)
    except np.linalg.LinAlgError as exc:
        raise _no_convergence("cond", exc) from exc
    if s.size == 0:
        raise DimensionError((1, 1), m.shape, context="cond")
    smin = float(s[-1])
    if smin == 0.0:
        return float(np.inf)
    return float(s[0]) / smin


def expm(a: ArrayLike) -> Matrix:
    """Matrix exponential."""
    m = _matrix(a, "expm", square=True)
    try:
        out = sla.expm(m)
    except np.linalg.LinAlgError as exc:
        raise _singular("expm", exc) from exc
    if not np.all(np.isfinite(out)):
        raise ConvergenceError("expm overflowed", best_estimate=out, iterations=0)
    return np.asarray(out)


def is_psd(a: ArrayLike, tol: float | None = None) -> bool:
    """Whether ``a`` is symmetric positive semi-definite.

    Args:
        a: Square matrix.
        tol: Smallest eigenvalue allowed to be negative, in absolute terms.
            Defaults to ``n * eps * max|eigenvalue|``.

    A matrix that is not symmetric (relative tolerance 1e-8) returns ``False``.
    """
    m = _matrix(a, "is_psd", square=True)
    if m.size == 0:
        return True
    scale = float(np.max(np.abs(m)))
    if float(np.max(np.abs(m - m.conj().T))) > 1e-8 * max(scale, 1.0):
        return False
    try:
        w = sla.eigvalsh(m, check_finite=False)
    except np.linalg.LinAlgError as exc:
        raise _no_convergence("is_psd", exc) from exc
    if tol is None:
        tol = m.shape[0] * float(np.finfo(np.float64).eps) * float(np.max(np.abs(w)))
    return bool(w[0] >= -tol)
