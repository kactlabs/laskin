"""Discrete cosine and sine transforms (wrappers around ``scipy.fft``)."""
from __future__ import annotations

import numpy as np
import numpy.typing as npt
import scipy.fft as sfft

from laskin.fft._common import Norm, TransformType, check_norm

__all__ = ["dct", "dst", "idct", "idst"]


def _prepare(
    name: str, x: npt.ArrayLike, type: TransformType, norm: str
) -> npt.NDArray[np.float64]:
    check_norm(name, norm)
    if type not in (1, 2, 3, 4):
        raise ValueError(f"{name}: type must be 1, 2, 3 or 4, received {type!r}")
    a = np.asarray(x)
    if np.iscomplexobj(a):
        raise ValueError(f"{name}: input must be real")
    a = a.astype(np.float64, copy=False)
    if a.ndim == 0:
        raise ValueError(f"{name}: input must have at least one dimension")
    if not bool(np.isfinite(a).all()):
        raise ValueError(f"{name}: input must not contain NaN or infinity")
    return a


def dct(
    x: npt.ArrayLike, type: TransformType = 2, axis: int = -1, norm: Norm = "backward"
) -> npt.NDArray[np.float64]:
    """Discrete cosine transform of type 1, 2 (default), 3 or 4, any length.

    Wraps ``scipy.fft.dct``. Normalization: ``"backward"`` (default) applies no scale on the
    forward transform, ``"forward"`` scales it by the inverse of the unscaled round-trip
    factor, and ``"ortho"`` makes the transform orthonormal. Use the same ``norm`` in
    :func:`idct` to recover the input. Type 1 needs at least two samples.

    Args:
        x: Real samples, any unit, array of shape ``(..., n)`` along ``axis``.
        type: Transform type, 1, 2, 3 or 4.
        axis: Axis to transform.
        norm: ``"backward"``, ``"ortho"`` or ``"forward"``.

    Returns:
        Real coefficients with the shape of ``x``.

    Raises:
        ValueError: If ``norm`` or ``type`` is invalid, the input is complex, a scalar or
            contains NaN or infinity, or a type 1 input has fewer than two samples.

    Example:
        >>> import numpy as np
        >>> from laskin.fft import dct
        >>> np.allclose(dct([1.0, 1.0, 1.0, 1.0], norm="ortho"), [2.0, 0.0, 0.0, 0.0])
        True

    Reference:
        Ahmed, Natarajan and Rao (1974); ``scipy.fft.dct``.
    """
    a = _prepare("dct", x, type, norm)
    return np.asarray(sfft.dct(a, type=type, axis=axis, norm=norm), dtype=np.float64)


def idct(
    x: npt.ArrayLike, type: TransformType = 2, axis: int = -1, norm: Norm = "backward"
) -> npt.NDArray[np.float64]:
    """Inverse discrete cosine transform of the given ``type``.

    Wraps ``scipy.fft.idct``. ``idct(dct(x, type=t, norm=m), type=t, norm=m)`` recovers ``x``
    for every type ``t`` and mode ``m``. Normalization modes are as in :func:`dct`.

    Args:
        x: Real coefficients, array of shape ``(..., n)`` along ``axis``.
        type: Type of the forward transform that is being undone, 1, 2, 3 or 4.
        axis: Axis to transform.
        norm: ``"backward"``, ``"ortho"`` or ``"forward"``. Must match the forward call.

    Returns:
        Real samples with the shape of ``x``.

    Raises:
        ValueError: If ``norm`` or ``type`` is invalid, the input is complex, a scalar or
            contains NaN or infinity, or a type 1 input has fewer than two samples.

    Example:
        >>> import numpy as np
        >>> from laskin.fft import dct, idct
        >>> x = np.array([1.0, 3.0, 2.0])
        >>> np.allclose(idct(dct(x)), x)
        True

    Reference:
        Ahmed, Natarajan and Rao (1974); ``scipy.fft.idct``.
    """
    a = _prepare("idct", x, type, norm)
    return np.asarray(sfft.idct(a, type=type, axis=axis, norm=norm), dtype=np.float64)


def dst(
    x: npt.ArrayLike, type: TransformType = 2, axis: int = -1, norm: Norm = "backward"
) -> npt.NDArray[np.float64]:
    """Discrete sine transform of type 1, 2 (default), 3 or 4, any length.

    Wraps ``scipy.fft.dst``. Normalization modes are as in :func:`dct`. Use the same
    ``norm`` in :func:`idst` to recover the input.

    Args:
        x: Real samples, any unit, array of shape ``(..., n)`` along ``axis``.
        type: Transform type, 1, 2, 3 or 4.
        axis: Axis to transform.
        norm: ``"backward"``, ``"ortho"`` or ``"forward"``.

    Returns:
        Real coefficients with the shape of ``x``.

    Raises:
        ValueError: If ``norm`` or ``type`` is invalid, or the input is complex, a scalar or
            contains NaN or infinity.

    Example:
        >>> import numpy as np
        >>> from laskin.fft import dst
        >>> dst([1.0, 2.0, 3.0]).shape
        (3,)

    Reference:
        Britanak, Yip and Rao (2007), Discrete Cosine and Sine Transforms; ``scipy.fft.dst``.
    """
    a = _prepare("dst", x, type, norm)
    return np.asarray(sfft.dst(a, type=type, axis=axis, norm=norm), dtype=np.float64)


def idst(
    x: npt.ArrayLike, type: TransformType = 2, axis: int = -1, norm: Norm = "backward"
) -> npt.NDArray[np.float64]:
    """Inverse discrete sine transform of the given ``type``.

    Wraps ``scipy.fft.idst``. ``idst(dst(x, type=t, norm=m), type=t, norm=m)`` recovers ``x``
    for every type ``t`` and mode ``m``. Normalization modes are as in :func:`dct`.

    Args:
        x: Real coefficients, array of shape ``(..., n)`` along ``axis``.
        type: Type of the forward transform that is being undone, 1, 2, 3 or 4.
        axis: Axis to transform.
        norm: ``"backward"``, ``"ortho"`` or ``"forward"``. Must match the forward call.

    Returns:
        Real samples with the shape of ``x``.

    Raises:
        ValueError: If ``norm`` or ``type`` is invalid, or the input is complex, a scalar or
            contains NaN or infinity.

    Example:
        >>> import numpy as np
        >>> from laskin.fft import dst, idst
        >>> x = np.array([1.0, 3.0, 2.0])
        >>> np.allclose(idst(dst(x)), x)
        True

    Reference:
        Britanak, Yip and Rao (2007), Discrete Cosine and Sine Transforms; ``scipy.fft.idst``.
    """
    a = _prepare("idst", x, type, norm)
    return np.asarray(sfft.idst(a, type=type, axis=axis, norm=norm), dtype=np.float64)
