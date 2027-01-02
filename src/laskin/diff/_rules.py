"""Rule table for derivative types.

Each supported NumPy ufunc has one :class:`Rule`. A rule holds the value function
and, for every argument, the first and second partial derivatives.
:class:`~laskin.diff.Gradient` uses ``first``; :class:`~laskin.diff.Hessian` uses both.

Calling conventions, for a rule with inputs ``x0, x1, ...`` and value ``y``:

- ``value(*x)`` returns ``y``.
- ``first[i](*x, y)`` returns ``∂y/∂x_i``.
- ``second[i][j](*x, y)`` returns ``∂²y/∂x_i ∂x_j``.

All functions take and return ``float64`` arrays that broadcast together.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import scipy.special as sp
from numpy.typing import NDArray

__all__ = ["ALL_RULES", "COMPARISONS", "RULES", "SPECIAL_RULES", "Rule"]

Array = NDArray[np.float64]
Fn = Callable[..., Array]


@dataclass(frozen=True, slots=True)
class Rule:
    """Value and derivative functions of one ufunc.

    Attributes:
        nin: Number of inputs.
        value: ``value(*x)``.
        first: One partial-derivative function per input, ``first[i](*x, y)``.
        second: ``second[i][j](*x, y)``, symmetric in ``i`` and ``j``.
    """

    nin: int
    value: Fn
    first: tuple[Fn, ...]
    second: tuple[tuple[Fn, ...], ...] | None = None


def _one(*_: Array) -> Array:
    return np.ones(())


def _minus_one(*_: Array) -> Array:
    return -np.ones(())


def _power_dx(x: Array, p: Array, y: Array) -> Array:
    return np.asarray(np.where(p == 0.0, 0.0, p * np.power(x, p - 1.0)), dtype=np.float64)


def _power_dp(x: Array, p: Array, y: Array) -> Array:
    return np.asarray(y * np.log(x), dtype=np.float64)


def _abs_d(x: Array, y: Array) -> Array:
    # Undefined at 0: report NaN rather than picking a sub-gradient.
    return np.asarray(np.where(x == 0.0, np.nan, np.sign(x)), dtype=np.float64)


def _zero(*_: Array) -> Array:
    return np.zeros(())


def _u(value: Fn, d: Fn, d2: Fn) -> Rule:
    """Rule for a unary function with first partial ``d(x, y)`` and second ``d2(x, y)``."""
    return Rule(nin=1, value=value, first=(d,), second=((d2,),))


def _abs_d2(x: Array, y: Array) -> Array:
    # Zero away from 0; undefined (NaN) at 0, like the first derivative.
    return np.asarray(np.where(x == 0.0, np.nan, 0.0), dtype=np.float64)


def _power_dxx(x: Array, p: Array, y: Array) -> Array:
    return np.asarray(
        np.where(p * (p - 1.0) == 0.0, 0.0, p * (p - 1.0) * np.power(x, p - 2.0)),
        dtype=np.float64,
    )


def _power_dxp(x: Array, p: Array, y: Array) -> Array:
    return np.asarray(np.power(x, p - 1.0) * (1.0 + p * np.log(x)), dtype=np.float64)


def _power_dpp(x: Array, p: Array, y: Array) -> Array:
    return np.asarray(y * np.log(x) ** 2, dtype=np.float64)


def _atan2_daa(a: Array, b: Array, y: Array) -> Array:
    return np.asarray(-2.0 * a * b / (a * a + b * b) ** 2, dtype=np.float64)


def _atan2_dab(a: Array, b: Array, y: Array) -> Array:
    return np.asarray((a * a - b * b) / (a * a + b * b) ** 2, dtype=np.float64)


def _atan2_dbb(a: Array, b: Array, y: Array) -> Array:
    return np.asarray(2.0 * a * b / (a * a + b * b) ** 2, dtype=np.float64)


_TWO_OVER_SQRT_PI = 2.0 / np.sqrt(np.pi)
_HALF_SQRT_PI = 0.5 * np.sqrt(np.pi)


def _trigamma(x: Array) -> Array:
    return np.asarray(sp.polygamma(1, x), dtype=np.float64)


def _gamma_d(x: Array, y: Array) -> Array:
    return np.asarray(y * sp.digamma(x), dtype=np.float64)


def _gamma_d2(x: Array, y: Array) -> Array:
    return np.asarray(y * (sp.digamma(x) ** 2 + _trigamma(x)), dtype=np.float64)


def _erf_d(x: Array, y: Array) -> Array:
    return np.asarray(_TWO_OVER_SQRT_PI * np.exp(-x * x), dtype=np.float64)


def _erf_d2(x: Array, y: Array) -> Array:
    return np.asarray(-2.0 * x * _erf_d(x, y), dtype=np.float64)


def _erfinv_d(x: Array, y: Array) -> Array:
    return np.asarray(_HALF_SQRT_PI * np.exp(y * y), dtype=np.float64)


def _erfinv_d2(x: Array, y: Array) -> Array:
    return np.asarray(2.0 * y * _erfinv_d(x, y) ** 2, dtype=np.float64)


RULES: dict[np.ufunc, Rule] = {
    # Arithmetic.
    np.add: Rule(2, np.add, (_one, _one), ((_zero, _zero), (_zero, _zero))),
    np.subtract: Rule(2, np.subtract, (_one, _minus_one), ((_zero, _zero), (_zero, _zero))),
    np.multiply: Rule(
        2,
        np.multiply,
        (lambda a, b, y: b, lambda a, b, y: a),
        ((_zero, _one), (_one, _zero)),
    ),
    np.true_divide: Rule(
        2,
        np.true_divide,
        (lambda a, b, y: 1.0 / b, lambda a, b, y: -y / b),
        (
            (_zero, lambda a, b, y: -1.0 / (b * b)),
            (lambda a, b, y: -1.0 / (b * b), lambda a, b, y: 2.0 * y / (b * b)),
        ),
    ),
    np.power: Rule(
        2,
        np.power,
        (_power_dx, _power_dp),
        ((_power_dxx, _power_dxp), (_power_dxp, _power_dpp)),
    ),
    np.negative: _u(np.negative, _minus_one, _zero),
    np.positive: _u(np.positive, _one, _zero),
    np.square: _u(np.square, lambda x, y: 2.0 * x, lambda x, y: 2.0 * np.ones_like(x)),
    np.reciprocal: _u(np.reciprocal, lambda x, y: -y * y, lambda x, y: 2.0 * y**3),
    np.absolute: _u(np.absolute, _abs_d, _abs_d2),
    # Powers, exponential, logarithm.
    np.sqrt: _u(np.sqrt, lambda x, y: 0.5 / y, lambda x, y: -0.25 / (x * y)),
    np.exp: _u(np.exp, lambda x, y: y, lambda x, y: y),
    np.log: _u(np.log, lambda x, y: 1.0 / x, lambda x, y: -1.0 / (x * x)),
    # Trigonometric.
    np.sin: _u(np.sin, lambda x, y: np.cos(x), lambda x, y: -y),
    np.cos: _u(np.cos, lambda x, y: -np.sin(x), lambda x, y: -y),
    np.tan: _u(np.tan, lambda x, y: 1.0 + y * y, lambda x, y: 2.0 * y * (1.0 + y * y)),
    # Inverse trigonometric.
    np.arcsin: _u(
        np.arcsin,
        lambda x, y: 1.0 / np.sqrt(1.0 - x * x),
        lambda x, y: x / (1.0 - x * x) ** 1.5,
    ),
    np.arccos: _u(
        np.arccos,
        lambda x, y: -1.0 / np.sqrt(1.0 - x * x),
        lambda x, y: -x / (1.0 - x * x) ** 1.5,
    ),
    np.arctan: _u(
        np.arctan,
        lambda x, y: 1.0 / (1.0 + x * x),
        lambda x, y: -2.0 * x / (1.0 + x * x) ** 2,
    ),
    np.arctan2: Rule(
        2,
        np.arctan2,
        (
            lambda a, b, y: b / (a * a + b * b),
            lambda a, b, y: -a / (a * a + b * b),
        ),
        ((_atan2_daa, _atan2_dab), (_atan2_dab, _atan2_dbb)),
    ),
    # Hyperbolic and inverse hyperbolic.
    np.sinh: _u(np.sinh, lambda x, y: np.cosh(x), lambda x, y: y),
    np.cosh: _u(np.cosh, lambda x, y: np.sinh(x), lambda x, y: y),
    np.tanh: _u(np.tanh, lambda x, y: 1.0 - y * y, lambda x, y: -2.0 * y * (1.0 - y * y)),
    np.arcsinh: _u(
        np.arcsinh,
        lambda x, y: 1.0 / np.sqrt(x * x + 1.0),
        lambda x, y: -x / (x * x + 1.0) ** 1.5,
    ),
    np.arccosh: _u(
        np.arccosh,
        lambda x, y: 1.0 / np.sqrt(x * x - 1.0),
        lambda x, y: -x / (x * x - 1.0) ** 1.5,
    ),
    np.arctanh: _u(
        np.arctanh,
        lambda x, y: 1.0 / (1.0 - x * x),
        lambda x, y: 2.0 * x / (1.0 - x * x) ** 2,
    ),
}

#: Rules for ``scipy.special`` ufuncs (Requirement 14.3). Poles and domain edges give
#: non-finite derivatives. Kept apart from :data:`RULES`, which holds NumPy ufuncs.
SPECIAL_RULES: dict[np.ufunc, Rule] = {
    sp.gamma: _u(sp.gamma, _gamma_d, _gamma_d2),
    sp.gammaln: _u(sp.gammaln, lambda x, y: np.asarray(sp.digamma(x)), lambda x, y: _trigamma(x)),
    sp.erf: _u(sp.erf, _erf_d, _erf_d2),
    sp.erfc: _u(sp.erfc, lambda x, y: -_erf_d(x, y), lambda x, y: -_erf_d2(x, y)),
    sp.erfinv: _u(sp.erfinv, _erfinv_d, _erfinv_d2),
    # erfcinv(x) = erfinv(1 - x): the first derivative changes sign, the second does not.
    sp.erfcinv: _u(sp.erfcinv, lambda x, y: -_erfinv_d(x, y), _erfinv_d2),
}
#: Every ufunc that ``Gradient`` and ``Hessian`` dispatch on.
ALL_RULES: dict[np.ufunc, Rule] = {**RULES, **SPECIAL_RULES}
# Ufuncs that use values only and return plain arrays (Requirement 2.3).
COMPARISONS: frozenset[np.ufunc] = frozenset(
    {
        np.greater,
        np.greater_equal,
        np.less,
        np.less_equal,
        np.equal,
        np.not_equal,
        np.isfinite,
        np.isnan,
        np.isinf,
    }
)
