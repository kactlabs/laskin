"""Shared result type and helpers for quadrature."""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

__all__ = ["QuadratureResult"]


@dataclass(frozen=True, slots=True)
class QuadratureResult:
    """Result of a quadrature.

    Attributes:
        value: The integral estimate, in the units of ``f`` times the units of ``x``.
        error: Estimated absolute error of ``value``, in the same units as ``value``.
        evaluations: Number of integrand evaluations. For a rule over the sphere it counts
            points.
    """

    value: float
    error: float
    evaluations: int


def _evaluate(f: Callable[[float], float], x: float) -> float:
    value = float(f(x))
    if not math.isfinite(value):
        raise ValueError(f"integrand returned a non-finite value ({value}) at x={x!r}")
    return value


def _finite_limits(a: float, b: float) -> tuple[float, float]:
    a, b = float(a), float(b)
    if not (math.isfinite(a) and math.isfinite(b)):
        raise ValueError("integration limits must be finite for this rule")
    return a, b
