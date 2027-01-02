"""Chain rule for functions that compute their own derivatives in closed form."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray

from laskin.diff._gradient import Gradient
from laskin.diff._gradient import _apply_rule as _gradient_rule
from laskin.diff._hessian import Hessian
from laskin.diff._hessian import _apply_rule as _hessian_rule
from laskin.diff._rules import Rule

__all__ = ["chain_unary"]

Array = NDArray[np.float64]


def chain_unary(
    x: Gradient | Hessian,
    value: Array,
    first: Array,
    second: Callable[[], Array],
) -> Gradient | Hessian:
    """Compose a scalar function ``f`` of ``x`` from its values and derivatives.

    Args:
        x: Derivative-type argument. Its value must broadcast to ``value``.
        value: ``f(x.value)``.
        first: ``f'(x.value)``, same shape as ``value``.
        second: Called only for a :class:`Hessian`; returns ``f''(x.value)``.

    Returns:
        ``f(x)`` of the same kind as ``x``, with the shape of ``value``.
    """
    x_full: Any = x * np.ones(value.shape)  # broadcast, keeping the derivatives
    if isinstance(x, Gradient):
        rule = Rule(1, lambda _v: value, (lambda _v, _y: first,))
        return _gradient_rule(rule, (x_full,))
    rule = Rule(
        1,
        lambda _v: value,
        (lambda _v, _y: first,),
        ((lambda _v, _y: second(),),),
    )
    return _hessian_rule(rule, (x_full,))
