"""Properties 2 and 4 for the ODE solvers.
**Property 2: Values do not depend on derivative tracking.**
**Property 4: Integration is reversible.**
**Validates: Requirements 3.1, 3.5, 17.1**
Property 2: for any smooth problem, the values of a run started from a ``Gradient`` (from
``variables``) match the plain run to a relative difference of 1e-12 or better, for
``DormandPrince54``, ``DormandPrince853`` and ``RungeKutta4``. The relative difference is
``max|a - b| / max(max|b|, 1e-300)``.
Property 4: integrating forward over ``[0, T]`` and then backward over ``[T, 0]`` returns the
initial state. The allowed error is scaled to the solver settings: for the adaptive solvers
``_REVERSE_FACTOR * (rtol * scale + atol)`` with ``scale = max(1, max|y|)`` along the forward
path; for ``RungeKutta4`` with step ``h``, ``_REVERSE_FACTOR_RK4 * h**4 * scale * T``.
Problem families (all smooth, with bounded parameters)
------------------------------------------------------
* linear system ``y' = A y`` with entries of ``A`` in ``[-1, 1]``;
* damped oscillator ``x'' = -w^2 x - c x'`` with ``w`` in ``[0.5, 3]``, ``c`` in ``[0, 1]``;
* Kepler-like orbit with ``mu = 1`` in the plane, start radius 1, speed giving an
  eccentricity below about 0.6 so the orbit stays away from the singularity.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

import laskin as lk
from laskin.diff import Gradient, variables
from laskin.ode import DormandPrince54, DormandPrince853, RungeKutta4

Vec = NDArray[np.float64]
Rhs = Callable[[float, Any], Any]
_SETTINGS = settings(max_examples=100, deadline=None)
_RTOL = 1e-9
_ATOL = 1e-11
_STEP = 0.01
_REVERSE_FACTOR = 1e3
_REVERSE_FACTOR_RK4 = 1e2
_VALUE_REL = 1e-12


def _make_solver(name: str) -> Any:
    if name == "dp54":
        return DormandPrince54(rtol=_RTOL, atol=_ATOL)
    if name == "dp853":
        return DormandPrince853(rtol=_RTOL, atol=_ATOL)
    return RungeKutta4(step=_STEP)


_solver_name = st.sampled_from(["dp54", "dp853", "rk4"])
_unit = st.floats(min_value=-1.0, max_value=1.0, allow_nan=False, allow_infinity=False)
_horizon = st.floats(min_value=0.5, max_value=3.0, allow_nan=False, allow_infinity=False)


@st.composite
def _problems(draw: st.DrawFn) -> tuple[Rhs, Vec]:
    """Draw a smooth right-hand side and an initial state."""
    kind = draw(st.sampled_from(["linear", "oscillator", "kepler"]))
    if kind == "linear":
        n = draw(st.integers(min_value=1, max_value=4))
        a = np.array(draw(st.lists(_unit, min_size=n * n, max_size=n * n))).reshape(n, n)
        y0 = np.array(draw(st.lists(_unit, min_size=n, max_size=n)))

        def linear(t: float, y: Any) -> Any:
            return a @ y

        return linear, y0
    if kind == "oscillator":
        w = draw(st.floats(min_value=0.5, max_value=3.0))
        c = draw(st.floats(min_value=0.0, max_value=1.0))
        y0 = np.array(draw(st.lists(_unit, min_size=2, max_size=2)))

        def oscillator(t: float, y: Any) -> Any:
            return lk.concat([y[1:2], -(w * w) * y[0:1] - c * y[1:2]])

        return oscillator, y0
    speed = draw(st.floats(min_value=0.8, max_value=1.2))

    def kepler(t: float, y: Any) -> Any:
        r = y[0:2]
        return lk.concat([y[2:4], -r / lk.norm(r) ** 3])

    return kepler, np.array([1.0, 0.0, 0.0, speed])


def _plain(solver: Any, rhs: Rhs, horizon: float, y0: Vec) -> Vec:
    res = solver.solve(rhs, (0.0, horizon), y0)
    assert isinstance(res.y, np.ndarray)
    return res.y


@pytest.mark.req("3.1", "3.5", "17.1")
@_SETTINGS
@given(problem=_problems(), horizon=_horizon, name=_solver_name)
def test_values_do_not_depend_on_derivative_tracking(
    problem: tuple[Rhs, Vec], horizon: float, name: str
) -> None:
    """Property 2: Values do not depend on derivative tracking.
    **Validates: Requirements 3.1, 3.5, 17.1**
    """
    rhs, y0 = problem
    plain = _plain(_make_solver(name), rhs, horizon, y0)
    tracked = _make_solver(name).solve(rhs, (0.0, horizon), variables(y0)).y
    assert isinstance(tracked, Gradient)
    rel = float(np.max(np.abs(tracked.value - plain))) / max(float(np.max(np.abs(plain))), 1e-300)
    assert rel <= _VALUE_REL, f"relative difference {rel:.3e}"


@pytest.mark.req("3.1", "3.5", "17.1")
@_SETTINGS
@given(problem=_problems(), horizon=_horizon, name=_solver_name)
def test_integration_is_reversible(problem: tuple[Rhs, Vec], horizon: float, name: str) -> None:
    """Property 4: Integration is reversible.
    **Validates: Requirements 3.1, 3.5, 17.1**
    """
    rhs, y0 = problem
    solver = _make_solver(name)
    forward = solver.solve(rhs, (0.0, horizon), y0)
    assert isinstance(forward.y, np.ndarray)
    back = solver.solve(rhs, (horizon, 0.0), forward.y)
    assert isinstance(back.y, np.ndarray)
    scale = max(1.0, float(np.max(np.abs(y0))), float(np.max(np.abs(forward.y))))
    if name == "rk4":
        allowed = _REVERSE_FACTOR_RK4 * _STEP**4 * scale * horizon
    else:
        allowed = _REVERSE_FACTOR * (_RTOL * scale + _ATOL)
    err = float(np.max(np.abs(back.y - y0)))
    assert err <= allowed, f"error {err:.3e} > allowed {allowed:.3e}"
