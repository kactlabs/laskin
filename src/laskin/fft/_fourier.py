"""Complex and real fast Fourier transforms (wrappers around ``scipy.fft``)."""
from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import scipy.fft as sfft

from laskin.fft._common import Norm, check_norm

__all__ = ["fft", "ifft", "irfft", "rfft"]


def _prepare(name: str, x: npt.ArrayLike, n: int | None, norm: str) -> npt.NDArray[Any]:
    check_norm(name, norm)
    if n is not None and n < 1:
        raise ValueError(f"{name}: n must be a positive integer, received {n}")
    a = np.asarray(x)
    if a.ndim == 0:
        raise ValueError(f"{name}: input must have at least one dimension")
    if not bool(np.isfinite(a).all()):
        raise ValueError(f"{name}: input must not contain NaN or infinity")
    return a


def fft(
    x: npt.ArrayLike, n: int | None = None, axis: int = -1, norm: Norm = "backward"
) -> npt.NDArray[np.complex128]:
    """Discrete Fourier transform ``X[k] = sum_j x[j] exp(-2 pi i j k / n)`` of any length.

    Wraps ``scipy.fft.fft``. Any length is accepted, not only powers of two. Normalization:
    ``"backward"`` (default) applies no scale, ``"forward"`` scales by 1/n and ``"ortho"``
    scales by 1/sqrt(n). Use the same ``norm`` in :func:`ifft` to recover the input.

    Args:
        x: Real or complex samples, any unit, array of shape ``(..., n)`` along ``axis``.
        n: Transform length. The input is cropped or zero padded to it. Defaults to the
            length of ``x`` along ``axis``.
        axis: Axis to transform.
        norm: ``"backward"``, ``"ortho"`` or ``"forward"``.

    Returns:
        Complex spectrum, in the unit of ``x`` times the scale of ``norm``, with the shape
        of ``x`` except that ``axis`` has length ``n``.

    Raises:
        ValueError: If ``norm`` is not one of the three modes, ``n`` is less than 1, the input
            is a scalar or contains NaN or infinity.

    Example:
        >>> import numpy as np
        >>> from laskin.fft import fft
        >>> np.allclose(fft([1.0, 0.0, 0.0]), [1.0, 1.0, 1.0])
        True

    Reference:
        Cooley and Tukey (1965); ``scipy.fft.fft``.
    """
    a = _prepare("fft", x, n, norm)
    return np.asarray(sfft.fft(a, n=n, axis=axis, norm=norm), dtype=np.complex128)


def ifft(
    x: npt.ArrayLike, n: int | None = None, axis: int = -1, norm: Norm = "backward"
) -> npt.NDArray[np.complex128]:
    """Inverse discrete Fourier transform, any length.

    Wraps ``scipy.fft.ifft``. Normalization: ``"backward"`` (default) scales by 1/n,
    ``"forward"`` applies no scale and ``"ortho"`` scales by 1/sqrt(n). ``ifft(fft(x, norm=m),
    norm=m)`` recovers ``x`` for every mode ``m``.

    Args:
        x: Complex spectrum, array of shape ``(..., n)`` along ``axis``.
        n: Transform length. The input is cropped or zero padded to it. Defaults to the
            length of ``x`` along ``axis``.
        axis: Axis to transform.
        norm: ``"backward"``, ``"ortho"`` or ``"forward"``. Must match the forward call.

    Returns:
        Complex samples with the shape of ``x`` except that ``axis`` has length ``n``.

    Raises:
        ValueError: If ``norm`` is not one of the three modes, ``n`` is less than 1, the input
            is a scalar or contains NaN or infinity.

    Example:
        >>> import numpy as np
        >>> from laskin.fft import fft, ifft
        >>> x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        >>> np.allclose(ifft(fft(x, norm="ortho"), norm="ortho"), x)
        True

    Reference:
        Cooley and Tukey (1965); ``scipy.fft.ifft``.
    """
    a = _prepare("ifft", x, n, norm)
    return np.asarray(sfft.ifft(a, n=n, axis=axis, norm=norm), dtype=np.complex128)


def rfft(
    x: npt.ArrayLike, n: int | None = None, axis: int = -1, norm: Norm = "backward"
) -> npt.NDArray[np.complex128]:
    """Fourier transform of real input, keeping the ``n // 2 + 1`` non-negative frequencies.

    Wraps ``scipy.fft.rfft``. Any length is accepted. Normalization as in :func:`fft`:
    ``"backward"`` (default) applies no scale, ``"forward"`` scales by 1/n and ``"ortho"``
    scales by 1/sqrt(n).

    Args:
        x: Real samples, any unit, array of shape ``(..., n)`` along ``axis``.
        n: Transform length. Defaults to the length of ``x`` along ``axis``.
        axis: Axis to transform.
        norm: ``"backward"``, ``"ortho"`` or ``"forward"``.

    Returns:
        Complex half spectrum with ``n // 2 + 1`` entries along ``axis``.

    Raises:
        ValueError: If ``norm`` is not one of the three modes, ``n`` is less than 1, the input
            is complex, a scalar, or contains NaN or infinity.

    Example:
        >>> import numpy as np
        >>> from laskin.fft import rfft
        >>> rfft([1.0, 2.0, 3.0, 4.0]).shape
        (3,)

    Reference:
        Cooley and Tukey (1965); ``scipy.fft.rfft``.
    """
    a = _prepare("rfft", x, n, norm)
    if np.iscomplexobj(a):
        raise ValueError("rfft: input must be real, use fft for complex input")
    return np.asarray(sfft.rfft(a, n=n, axis=axis, norm=norm), dtype=np.complex128)


def irfft(
    x: npt.ArrayLike, n: int | None = None, axis: int = -1, norm: Norm = "backward"
) -> npt.NDArray[np.float64]:
    """Inverse of :func:`rfft`, returning real samples.

    Wraps ``scipy.fft.irfft``. The output length ``n`` defaults to ``2 * (m - 1)`` for ``m``
    input entries, which is right for even original lengths. Pass ``n`` explicitly to recover
    an odd length. Normalization: ``"backward"`` (default) scales by 1/n, ``"forward"`` applies
    no scale and ``"ortho"`` scales by 1/sqrt(n). Use the same ``norm`` as the forward call.

    Args:
        x: Complex half spectrum, array of shape ``(..., m)`` along ``axis``.
        n: Length of the real output along ``axis``.
        axis: Axis to transform.
        norm: ``"backward"``, ``"ortho"`` or ``"forward"``.

    Returns:
        Real samples with ``n`` entries along ``axis``.

    Raises:
        ValueError: If ``norm`` is not one of the three modes, ``n`` is less than 1, the input
            is a scalar or contains NaN or infinity.

    Example:
        >>> import numpy as np
        >>> from laskin.fft import irfft, rfft
        >>> x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        >>> np.allclose(irfft(rfft(x), n=5), x)
        True

    Reference:
        Cooley and Tukey (1965); ``scipy.fft.irfft``.
    """
    a = _prepare("irfft", x, n, norm)
    return np.asarray(sfft.irfft(a, n=n, axis=axis, norm=norm), dtype=np.float64)
