"""Property 1: derivatives match numerical differences.

**Property 1: Derivatives match numerical differences.**
**Validates: Requirements 2.1, 2.2**

For every ufunc in the rule table (``laskin.diff._rules.RULES``), ``Gradient`` and
``Hessian`` results are compared with an independent numerical reference at random
points that keep away from singular points.

Reference methods and tolerances
--------------------------------
First derivatives: complex step, ``Im f(x + i h e_i) / h`` with ``h = 1e-30``. It has no
subtractive cancellation, so it is exact to rounding. Tolerance: ``rtol = 1e-12``,
``atol = 1e-13``. Functions that NumPy cannot evaluate analytically for complex input
use an equivalent analytic form with the same derivatives:

- ``arctan2(a, b)`` is checked as ``arctan(a / b)`` (differs by a constant for ``b < 0``).
- ``absolute(x)`` is checked as ``x * sign(Re x)`` (derivative ``sign(x)``, used for ``x != 0``).

Second derivatives: complex step cannot give them, so each first-derivative reference
is differentiated by a five-point central difference with step ``h = 2e-4`` (truncation
error ``O(h**4)``, rounding error about ``eps / h``). Tolerance: ``rtol = 1e-9``,
``atol = 1e-10``. This is looser than 1e-12 because the reference itself is a finite
difference; it is not a tolerance on the implementation.

Values are compared with the NumPy result at ``rtol = 1e-15``.

Each case runs on scalar elements (``g[0]``) and on 1-D arrays of 3 elements, through
NumPy dispatch (``np.sin(g)``) and through the alternative path (``laskin`` ops or
Python operators).
"""

from __future__ import annotations

import operator
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from laskin import _ops
from laskin.diff import Gradient, Hessian, variables
from laskin.diff._rules import RULES

Array = NDArray[np.float64]

STEP_1 = 1e-30
STEP_2 = 2e-4
FIRST_RTOL, FIRST_ATOL = 1e-12, 1e-13
SECOND_RTOL, SECOND_ATOL = 1e-9, 1e-10


# ----------------------------------------------------------------- strategies
def _floats(lo: float, hi: float) -> st.SearchStrategy[float]:
    return st.floats(lo, hi, allow_nan=False, allow_infinity=False)


def _away_from_zero(bound: float, far: float) -> st.SearchStrategy[float]:
    return st.one_of(_floats(-far, -bound), _floats(bound, far))


@dataclass(frozen=True)
class Case:
    """One ufunc, its alternative spelling, a complex-analytic reference and domains."""

    name: str
    ufunc: np.ufunc
    alt: Callable[..., Any]
    ref: Callable[..., Any]
    domains: tuple[st.SearchStrategy[float], ...]

    @property
    def nin(self) -> int:
        return len(self.domains)


_WIDE = _floats(-5.0, 5.0)
_UNIT = _floats(-0.9, 0.9)
_HALF = _floats(-3.0, 3.0)

CASES: tuple[Case, ...] = (
    Case("add", np.add, operator.add, operator.add, (_WIDE, _WIDE)),
    Case("subtract", np.subtract, operator.sub, operator.sub, (_WIDE, _WIDE)),
    Case("multiply", np.multiply, operator.mul, operator.mul, (_WIDE, _WIDE)),
    Case(
        "true_divide",
        np.true_divide,
        operator.truediv,
        operator.truediv,
        (_WIDE, _away_from_zero(0.5, 5.0)),
    ),
    Case("power", np.power, operator.pow, np.power, (_floats(0.3, 4.0), _floats(-2.0, 3.0))),
    Case("negative", np.negative, operator.neg, operator.neg, (_WIDE,)),
    Case("positive", np.positive, operator.pos, operator.pos, (_WIDE,)),
    Case("square", np.square, _ops.square, np.square, (_WIDE,)),
    Case(
        "reciprocal",
        np.reciprocal,
        lambda x: 1.0 / x,
        lambda x: 1.0 / x,
        (_away_from_zero(0.5, 5.0),),
    ),
    Case(
        "absolute",
        np.absolute,
        _ops.absolute,
        lambda z: z * np.sign(np.real(z)),
        (_away_from_zero(0.5, 5.0),),
    ),
    Case("sqrt", np.sqrt, _ops.sqrt, np.sqrt, (_floats(0.3, 9.0),)),
    Case("exp", np.exp, _ops.exp, np.exp, (_HALF,)),
    Case("log", np.log, _ops.log, np.log, (_floats(0.3, 9.0),)),
    Case("sin", np.sin, _ops.sin, np.sin, (_floats(-10.0, 10.0),)),
    Case("cos", np.cos, _ops.cos, np.cos, (_floats(-10.0, 10.0),)),
    Case("tan", np.tan, _ops.tan, np.tan, (_floats(-1.2, 1.2),)),
    Case("arcsin", np.arcsin, _ops.arcsin, np.arcsin, (_UNIT,)),
    Case("arccos", np.arccos, _ops.arccos, np.arccos, (_UNIT,)),
    Case("arctan", np.arctan, _ops.arctan, np.arctan, (_WIDE,)),
    Case(
        "arctan2",
        np.arctan2,
        _ops.arctan2,
        lambda a, b: np.arctan(a / b),
        (_WIDE, _away_from_zero(0.5, 5.0)),
    ),
    Case("sinh", np.sinh, _ops.sinh, np.sinh, (_HALF,)),
    Case("cosh", np.cosh, _ops.cosh, np.cosh, (_HALF,)),
    Case("tanh", np.tanh, _ops.tanh, np.tanh, (_HALF,)),
    Case("arcsinh", np.arcsinh, _ops.arcsinh, np.arcsinh, (_WIDE,)),
    Case("arccosh", np.arccosh, _ops.arccosh, np.arccosh, (_floats(1.1, 6.0),)),
    Case("arctanh", np.arctanh, _ops.arctanh, np.arctanh, (_UNIT,)),
)


# ------------------------------------------------------------------ reference
def _first_ref(case: Case, x: list[float], i: int) -> float:
    """Complex-step derivative of ``case.ref`` with respect to argument ``i``."""
    z: list[Any] = [complex(v) for v in x]
    z[i] = complex(x[i], STEP_1)
    return float(np.imag(case.ref(*z)) / STEP_1)


def _second_ref(case: Case, x: list[float], i: int, j: int) -> float:
    """Five-point central difference in argument ``j`` of the complex-step first derivative."""
    h = STEP_2

    def d(shift: float) -> float:
        xs = list(x)
        xs[j] += shift
        return _first_ref(case, xs, i)

    return (-d(2 * h) + 8.0 * d(h) - 8.0 * d(-h) + d(-2 * h)) / (12.0 * h)


def _expected(
    case: Case, points: list[list[float]], order: int
) -> tuple[Array, Array, Array | None]:
    """Reference value, first and second derivatives for ``m`` elements.

    ``points[i][k]`` is element ``k`` of argument ``i``. Parameter ``i * m + k`` is that
    element. Shapes: ``(m,)``, ``(m, P)``, ``(m, P, P)``.
    """
    nin, m = case.nin, len(points[0])
    p = nin * m
    value = np.zeros(m)
    first = np.zeros((m, p))
    second = np.zeros((m, p, p)) if order == 2 else None
    for k in range(m):
        x = [points[i][k] for i in range(nin)]
        value[k] = float(case.ufunc(*x))
        for i in range(nin):
            first[k, i * m + k] = _first_ref(case, x, i)
            if second is not None:
                for j in range(nin):
                    second[k, i * m + k, j * m + k] = _second_ref(case, x, i, j)
    return value, first, second


# ---------------------------------------------------------------------- check
def _check(
    case: Case,
    fn: Callable[..., Any],
    points: list[list[float]],
    order: int,
    scalar: bool,
) -> None:
    nin, m = case.nin, len(points[0])
    flat = np.array([v for arg in points for v in arg])
    g = variables(flat, order)
    if scalar:
        out = fn(*[g[i * m] for i in range(nin)])
    else:
        out = fn(*[g[i * m : (i + 1) * m] for i in range(nin)])
    expected_cls = Gradient if order == 1 else Hessian
    assert isinstance(out, expected_cls)

    value, first, second = _expected(case, points, order)
    if scalar:
        value, first = value[0], first[0]
        second = None if second is None else second[0]
    np.testing.assert_allclose(out.value, value, rtol=1e-15, atol=0.0)
    np.testing.assert_allclose(out.deriv, first, rtol=FIRST_RTOL, atol=FIRST_ATOL)
    if order == 2:
        assert isinstance(out, Hessian)
        assert second is not None
        np.testing.assert_allclose(out.second, second, rtol=SECOND_RTOL, atol=SECOND_ATOL)


def _draw_points(data: st.DataObject, case: Case, m: int) -> list[list[float]]:
    return [
        data.draw(st.lists(dom, min_size=m, max_size=m), label=f"arg{i}")
        for i, dom in enumerate(case.domains)
    ]


_IDS = [c.name for c in CASES]
_SETTINGS = settings(max_examples=150, deadline=None)


def test_cases_cover_the_rule_table() -> None:
    """Every ufunc with a rule has a case, and no case lacks a rule."""
    assert {c.ufunc for c in CASES} == set(RULES)
    assert all(RULES[c.ufunc].nin == c.nin for c in CASES)


# ------------------------------------------------------------ NumPy dispatch
@pytest.mark.req("2.1")
@pytest.mark.req("2.2")
@pytest.mark.parametrize("order", [1, 2], ids=["gradient", "hessian"])
@pytest.mark.parametrize("case", CASES, ids=_IDS)
@_SETTINGS
@given(data=st.data(), scalar=st.booleans())
def test_numpy_dispatch_matches_numerical(
    case: Case, order: int, data: st.DataObject, scalar: bool
) -> None:
    """``np.<ufunc>(g, ...)`` on scalar elements or 3-element arrays."""
    points = _draw_points(data, case, 1 if scalar else 3)
    _check(case, case.ufunc, points, order, scalar)


# ----------------------------------------------- laskin ops and operators
@pytest.mark.req("2.1")
@pytest.mark.req("2.2")
@pytest.mark.parametrize("order", [1, 2], ids=["gradient", "hessian"])
@pytest.mark.parametrize("case", CASES, ids=_IDS)
@_SETTINGS
@given(data=st.data(), scalar=st.booleans())
def test_laskin_ops_match_numerical(
    case: Case, order: int, data: st.DataObject, scalar: bool
) -> None:
    """``laskin`` ops or Python operators give the same derivatives as NumPy dispatch."""
    points = _draw_points(data, case, 1 if scalar else 3)
    _check(case, case.alt, points, order, scalar)
