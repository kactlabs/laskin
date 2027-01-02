"""Fast Walsh-Hadamard transform (own code, O(n log n))."""
from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from laskin.errors import DimensionError
from laskin.fft._common import Norm, check_norm

__all__ = ["hadamard", "ihadamard"]


def _butterflies(a: npt.NDArray[Any], axis: int) -> npt.NDArray[Any]:
    """Unscaled Hadamard transform along ``axis`` (length is a power of two)."""
    moved = np.moveaxis(a, axis, -1)
    n = moved.shape[-1]
    lead = moved.shape[:-1]
    out = np.array(moved, copy=True)
    h = 1
    while h < n:
        v = out.reshape(*lead, n // (2 * h), 2, h)
        top = v[..., 0, :] + v[..., 1, :]
        bottom = v[..., 0, :] - v[..., 1, :]
        v[..., 0, :] = top
        v[..., 1, :] = bottom
        h *= 2
    return np.moveaxis(out, -1, axis)


def _transform(
    name: str, x: npt.ArrayLike, axis: int, norm: str, forward: bool
) -> npt.NDArray[Any]:
    check_norm(name, norm)
    a = np.asarray(x)
    if a.ndim == 0:
        raise ValueError(f"{name}: input must have at least one dimension")
    a = a.astype(np.result_type(a.dtype, np.float64), copy=False)
    if not bool(np.isfinite(a).all()):
        raise ValueError(f"{name}: input must not contain NaN or infinity")
    n = a.shape[axis]
    if n < 1 or (n & (n - 1)) != 0:
        nearest = 1 if n < 1 else 1 << (n - 1).bit_length()
        expected = tuple(nearest if i == axis % a.ndim else s for i, s in enumerate(a.shape))
        raise DimensionError(expected, a.shape, context=f"{name}: length must be a power of two")
    out = _butterflies(a, axis)
    if norm == "ortho":
        out = out / np.sqrt(n)
    elif (norm == "forward") == forward:
        out = out / n
    return out


def hadamard(
    x: npt.ArrayLike, axis: int = -1, norm: Norm = "backward"
) -> npt.NDArray[Any]:
    """Fast Walsh-Hadamard transform in natural (Sylvester) order.

    Computes ``H x`` with ``H`` the ``n`` by ``n`` Sylvester Hadamard matrix (entries ±1),
    in ``n log2 n`` additions. The length along ``axis`` must be a power of two. Normalization:
    ``"backward"`` (default) applies no scale, ``"forward"`` scales by 1/n and ``"ortho"``
    scales by 1/sqrt(n). Use the same ``norm`` in :func:`ihadamard` to recover the input.

    Args:
        x: Real or complex samples, any unit, array of shape ``(..., n)`` along ``axis``
            with ``n`` a power of two (1 is allowed).
        axis: Axis to transform.
        norm: ``"backward"``, ``"ortho"`` or ``"forward"``.

    Returns:
        Coefficients with the shape and unit of ``x``, as float64 or complex128.

    Raises:
        DimensionError: If the length along ``axis`` is not a power of two. ``expected`` is the
            next power of two and ``received`` is the shape of ``x``.
        ValueError: If ``norm`` is not one of the three modes, the input is a scalar or
            contains NaN or infinity.

    Example:
        >>> from laskin.fft import hadamard
        >>> hadamard([1.0, 0.0, 1.0, 0.0]).tolist()
        [2.0, 2.0, 0.0, 0.0]

    Reference:
        Fino and Algazi (1976), Unified matrix treatment of the fast Walsh-Hadamard transform.
    """
    return _transform("hadamard", x, axis, norm, forward=True)


def ihadamard(
    x: npt.ArrayLike, axis: int = -1, norm: Norm = "backward"
) -> npt.NDArray[Any]:
    """Inverse fast Walsh-Hadamard transform in natural (Sylvester) order.

    The length along ``axis`` must be a power of two. Normalization: ``"backward"`` (default)
    scales by 1/n, ``"forward"`` applies no scale and ``"ortho"`` scales by 1/sqrt(n).
    ``ihadamard(hadamard(x, norm=m), norm=m)`` recovers ``x`` for every mode ``m``.

    Args:
        x: Real or complex coefficients, array of shape ``(..., n)`` along ``axis`` with ``n``
            a power of two.
        axis: Axis to transform.
        norm: ``"backward"``, ``"ortho"`` or ``"forward"``. Must match the forward call.

    Returns:
        Samples with the shape of ``x``, as float64 or complex128.

    Raises:
        DimensionError: If the length along ``axis`` is not a power of two.
        ValueError: If ``norm`` is not one of the three modes, the input is a scalar or
            contains NaN or infinity.

    Example:
        >>> from laskin.fft import ihadamard
        >>> ihadamard([2.0, 2.0, 0.0, 0.0]).tolist()
        [1.0, 0.0, 1.0, 0.0]

    Reference:
        Fino and Algazi (1976), Unified matrix treatment of the fast Walsh-Hadamard transform.
    """
    return _transform("ihadamard", x, axis, norm, forward=False)
