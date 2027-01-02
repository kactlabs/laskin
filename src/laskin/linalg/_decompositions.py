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
    """LU decomposition with partial pivoting. A singular ``a`` is factorized normally.

    Args:
        a: Matrix of shape ``(m, n)``, real or complex, finite. Any unit; results carry it as noted.

    Returns:
        ``LUResult`` with ``p`` ``(m, m)``, ``l`` ``(m, k)`` and ``u`` ``(k, n)``,
        ``k = min(m, n)``, such that ``a = p @ l @ u``. ``l`` and ``p`` are dimensionless,
        ``u`` has the unit of ``a``.

    Raises:
        TypeError: If ``a`` is a derivative type.
        DimensionError: If ``a`` is not 2-D.
        ValueError: If ``a`` contains non-finite values.
        SingularMatrixError: If the factorization fails.

    Example:
        >>> import numpy as np
        >>> f = lu([[4.0, 3.0], [6.0, 3.0]])
        >>> bool(np.allclose(f.p @ f.l @ f.u, [[4.0, 3.0], [6.0, 3.0]]))
        True

    Reference:
        Golub and Van Loan, Matrix Computations, 4th ed., section 3.2.
    """
    m = _matrix(a, "lu")
    try:
        p, lo, up = sla.lu(m, check_finite=False)
    except np.linalg.LinAlgError as exc:
        raise _singular("lu", exc) from exc
    return LUResult(p=p, l=lo, u=up)


def qr(a: ArrayLike) -> QRResult:
    """Economy QR decomposition.

    Args:
        a: Matrix of shape ``(m, n)``, real or complex, finite. Any unit; results carry it as noted.

    Returns:
        ``QRResult`` with ``q`` ``(m, k)`` orthonormal columns and ``r`` ``(k, n)`` upper
        triangular, ``k = min(m, n)``, such that ``a = q @ r``. ``r`` has the unit of ``a``.

    Raises:
        TypeError: If ``a`` is a derivative type.
        DimensionError: If ``a`` is not 2-D.
        ValueError: If ``a`` contains non-finite values.
        SingularMatrixError: If the factorization fails.

    Example:
        >>> import numpy as np
        >>> f = qr([[1.0, 0.0], [0.0, 2.0], [0.0, 0.0]])
        >>> f.q.shape, f.r.shape
        ((3, 2), (2, 2))

    Reference:
        Golub and Van Loan, Matrix Computations, 4th ed., section 5.2.
    """
    m = _matrix(a, "qr")
    try:
        q, r = sla.qr(m, mode="economic", check_finite=False)
    except np.linalg.LinAlgError as exc:
        raise _singular("qr", exc) from exc
    return QRResult(q=q, r=r)


def cholesky(a: ArrayLike) -> Matrix:
    """Lower Cholesky factor ``L`` with ``a = L @ L.conj().T``.

    Only the lower triangle of ``a`` is read. A NaN result is never returned.

    Args:
        a: Square matrix of shape ``(n, n)``, real or complex, finite.

    Returns:
        Lower triangular ``L`` of shape ``(n, n)``, in the square root of the unit of ``a``.

    Raises:
        TypeError: If ``a`` is a derivative type.
        DimensionError: If ``a`` is not 2-D or not square.
        ValueError: If ``a`` contains non-finite values.
        SingularMatrixError: If ``a`` is not positive definite.

    Example:
        >>> cholesky([[4.0, 2.0], [2.0, 3.0]])[0, 0]
        np.float64(2.0)

    Reference:
        Golub and Van Loan, Matrix Computations, 4th ed., section 4.2.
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
    """Economy singular value decomposition.

    Args:
        a: Matrix of shape ``(m, n)``, real or complex, finite. Any unit; results carry it as noted.

    Returns:
        ``SVDResult`` with ``u`` ``(m, k)``, ``s`` ``(k,)`` descending and ``vh`` ``(k, n)``,
        ``k = min(m, n)``, such that ``a = u @ diag(s) @ vh``. ``s`` has the unit of ``a``.

    Raises:
        TypeError: If ``a`` is a derivative type.
        DimensionError: If ``a`` is not 2-D.
        ValueError: If ``a`` contains non-finite values.
        ConvergenceError: If the algorithm does not converge.

    Example:
        >>> svd([[3.0, 0.0], [0.0, 4.0]]).s
        array([4., 3.])

    Reference:
        Golub and Van Loan, Matrix Computations, 4th ed., section 8.6.
    """
    m = _matrix(a, "svd")
    try:
        u, s, vh = sla.svd(m, full_matrices=False, check_finite=False)
    except np.linalg.LinAlgError as exc:
        raise _no_convergence("svd", exc) from exc
    return SVDResult(u=u, s=s, vh=vh)


def eigh(a: ArrayLike) -> EigenResult:
    """Eigen-decomposition of a symmetric or Hermitian matrix, eigenvalues ascending.

    Only the lower triangle of ``a`` is read.

    Args:
        a: Square matrix of shape ``(n, n)``, real or complex, finite.

    Returns:
        ``EigenResult`` with real ``values`` ``(n,)`` (unit of ``a``) and orthonormal ``vectors``
        ``(n, n)`` (columns).

    Raises:
        TypeError: If ``a`` is a derivative type.
        DimensionError: If ``a`` is not 2-D or not square.
        ValueError: If ``a`` contains non-finite values.
        ConvergenceError: If the algorithm does not converge.

    Example:
        >>> eigh([[2.0, 0.0], [0.0, 1.0]]).values
        array([1., 2.])

    Reference:
        Golub and Van Loan, Matrix Computations, 4th ed., section 8.4.
    """
    m = _matrix(a, "eigh", square=True)
    try:
        w, v = sla.eigh(m, check_finite=False)
    except np.linalg.LinAlgError as exc:
        raise _no_convergence("eigh", exc) from exc
    return EigenResult(values=w, vectors=v)


def eig(a: ArrayLike) -> EigenResult:
    """Eigen-decomposition of a general square matrix. Values may be complex.

    Args:
        a: Square matrix of shape ``(n, n)``, real or complex, finite.

    Returns:
        ``EigenResult`` with ``values`` ``(n,)`` (unit of ``a``, possibly complex) and ``vectors``
        ``(n, n)`` (unit-norm columns).

    Raises:
        TypeError: If ``a`` is a derivative type.
        DimensionError: If ``a`` is not 2-D or not square.
        ValueError: If ``a`` contains non-finite values.
        ConvergenceError: If the algorithm does not converge.

    Example:
        >>> import numpy as np
        >>> bool(np.allclose(np.sort(eig([[2.0, 0.0], [0.0, 1.0]]).values.real), [1.0, 2.0]))
        True

    Reference:
        Golub and Van Loan, Matrix Computations, 4th ed., section 7.5.
    """
    m = _matrix(a, "eig", square=True)
    try:
        w, v = sla.eig(m, check_finite=False)
    except np.linalg.LinAlgError as exc:
        raise _no_convergence("eig", exc) from exc
    return EigenResult(values=w, vectors=v)


def schur(a: ArrayLike) -> SchurResult:
    """Real Schur decomposition for real input, complex Schur for complex input.

    Args:
        a: Square matrix of shape ``(n, n)``, real or complex, finite.

    Returns:
        ``SchurResult`` with ``t`` ``(n, n)`` (quasi-)upper triangular, in the unit of ``a``, and
        orthogonal or unitary ``z`` ``(n, n)``, such that ``a = z @ t @ z.conj().T``.

    Raises:
        TypeError: If ``a`` is a derivative type.
        DimensionError: If ``a`` is not 2-D or not square.
        ValueError: If ``a`` contains non-finite values.
        ConvergenceError: If the algorithm does not converge.

    Example:
        >>> import numpy as np
        >>> s = schur([[1.0, 2.0], [0.0, 3.0]])
        >>> bool(np.allclose(s.z @ s.t @ s.z.T, [[1.0, 2.0], [0.0, 3.0]]))
        True

    Reference:
        Golub and Van Loan, Matrix Computations, 4th ed., section 7.4.
    """
    m = _matrix(a, "schur", square=True)
    try:
        t, z = sla.schur(m, check_finite=False)
    except np.linalg.LinAlgError as exc:
        raise _no_convergence("schur", exc) from exc
    return SchurResult(t=t, z=z)


def cond(a: ArrayLike) -> float:
    """2-norm condition number. Returns ``inf`` when ``a`` is exactly rank deficient.

    Args:
        a: Matrix of shape ``(m, n)``, real or complex, finite. Any unit; results carry it as noted.

    Returns:
        Dimensionless float, the ratio of the largest to the smallest singular value.

    Raises:
        TypeError: If ``a`` is a derivative type.
        DimensionError: If ``a`` is not 2-D.
        ValueError: If ``a`` contains non-finite values.
        DimensionError: If ``a`` has no elements.
        ConvergenceError: If the singular values cannot be computed.

    Example:
        >>> cond([[2.0, 0.0], [0.0, 1.0]])
        2.0

    Reference:
        Golub and Van Loan, Matrix Computations, 4th ed., section 2.6.
    """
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
    """Matrix exponential.

    Args:
        a: Square matrix of shape ``(n, n)``, real or complex, finite. Dimensionless,
            for example ``A * dt`` with ``A`` in 1/s and ``dt`` in s.

    Returns:
        ``exp(a)`` of shape ``(n, n)``, dimensionless.

    Raises:
        TypeError: If ``a`` is a derivative type.
        DimensionError: If ``a`` is not 2-D or not square.
        ValueError: If ``a`` contains non-finite values.
        ConvergenceError: If the result overflows.
        SingularMatrixError: If the computation fails.

    Example:
        >>> expm([[0.0, 0.0], [0.0, 0.0]])
        array([[1., 0.],
               [0., 1.]])

    Reference:
        Al-Mohy and Higham, A new scaling and squaring algorithm for the matrix
        exponential, SIAM J. Matrix Anal. Appl. 31(3), 2009.
    """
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

    A matrix that is not symmetric (relative tolerance 1e-8) returns ``False``.

    Args:
        a: Square matrix of shape ``(n, n)``, for example a covariance matrix.
        tol: Smallest eigenvalue allowed to be negative, in absolute terms and in the unit of
            ``a``. Defaults to ``n * eps * max|eigenvalue|``.

    Returns:
        ``True`` if the matrix is symmetric positive semi-definite within ``tol``.

    Raises:
        TypeError: If ``a`` is a derivative type.
        DimensionError: If ``a`` is not 2-D and square.
        ValueError: If ``a`` contains non-finite values.
        ConvergenceError: If the eigenvalue computation fails.

    Example:
        >>> is_psd([[1.0, 0.0], [0.0, -1.0]])
        False

    Reference:
        Golub and Van Loan, Matrix Computations, 4th ed., section 4.2.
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
