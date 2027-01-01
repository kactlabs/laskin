"""Unit tests for ODE solvers with derivative types (task 6.3)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

import laskin as lk
from laskin.diff import Gradient, Hessian, jacobian, variables
from laskin.ode import DormandPrince54, DormandPrince853, ODEResult, RungeKutta4

Vec = NDArray[np.float64]
Adaptive = type[DormandPrince54] | type[DormandPrince853]
ADAPTIVE: list[Adaptive] = [DormandPrince54, DormandPrince853]

MU = 1.0


def decay_with_k(t: float, s: Any) -> Any:
    """State ``s = [y, k]`` with ``y' = -k y`` and ``k' = 0``."""
    return lk.concat([-s[1:2] * s[0:1], 0.0 * s[1:2]])


def kepler(t: float, s: Any) -> Any:
    r = s[0:3]
    v = s[3:6]
    rn = lk.norm(r)
    return lk.concat([v, -MU * r / rn**3])


KEPLER_X0 = np.array([1.0, 0.0, 0.0, 0.0, 1.1, 0.2])


def kepler_plain(x0: Vec, tf: float, solver: Any) -> Vec:
    res = solver.solve(kepler, (0.0, tf), x0)
    assert isinstance(res.y, np.ndarray)
    return res.y


# --- sensitivities against analytic results ----------------------------------------------
@pytest.mark.req("3.4")
@pytest.mark.parametrize("cls", ADAPTIVE)
def test_decay_sensitivities_match_analytic(cls: Adaptive) -> None:
    y0, k, tf = 2.0, 0.7, 1.5
    s0 = variables([y0, k])
    res = cls(rtol=1e-11, atol=1e-13).solve(decay_with_k, (0.0, tf), s0)
    assert isinstance(res.y, Gradient)
    e = math.exp(-k * tf)
    assert res.y.value == pytest.approx([y0 * e, k], rel=1e-8)
    # d y(tf) / d y0 = e, d y(tf) / d k = -tf * y0 * e, and k is constant.
    assert res.y.deriv[0] == pytest.approx([e, -tf * y0 * e], rel=1e-7)
    assert res.y.deriv[1] == pytest.approx([0.0, 1.0], abs=1e-12)


@pytest.mark.req("3.4")
def test_rk4_propagates_derivatives() -> None:
    y0, k, tf = 2.0, 0.7, 1.0
    res = RungeKutta4(step=0.001).solve(decay_with_k, (0.0, tf), variables([y0, k]))
    assert isinstance(res.y, Gradient)
    assert res.y.deriv[0, 0] == pytest.approx(math.exp(-k * tf), rel=1e-9)


@pytest.mark.req("3.4")
def test_backward_integration_with_derivatives() -> None:
    y0, k, tf = 2.0, 0.7, -1.0
    res = DormandPrince853(rtol=1e-11, atol=1e-13).solve(
        decay_with_k, (0.0, tf), variables([y0, k])
    )
    assert isinstance(res.y, Gradient)
    assert res.y.deriv[0, 0] == pytest.approx(math.exp(-k * tf), rel=1e-8)


@pytest.mark.req("3.4")
def test_kepler_state_transition_matrix_matches_finite_differences() -> None:
    tf = 2.0
    solver = DormandPrince853(rtol=1e-12, atol=1e-14)
    res = solver.solve(kepler, (0.0, tf), variables(KEPLER_X0))
    assert isinstance(res.y, Gradient)
    stm = res.y.jacobian
    assert stm.shape == (6, 6)
    fd = np.empty((6, 6))
    for j in range(6):
        h = 1e-6
        plus, minus = KEPLER_X0.copy(), KEPLER_X0.copy()
        plus[j] += h
        minus[j] -= h
        fd[:, j] = (kepler_plain(plus, tf, solver) - kepler_plain(minus, tf, solver)) / (2 * h)
    assert stm == pytest.approx(fd, rel=1e-6, abs=1e-7)


@pytest.mark.req("3.4")
def test_stm_matches_jacobian_of_flow_function() -> None:
    solver = DormandPrince853(rtol=1e-12, atol=1e-14)
    res = solver.solve(kepler, (0.0, 1.0), variables(KEPLER_X0))
    assert isinstance(res.y, Gradient)

    def flow(x: Any) -> Any:
        return solver.solve(kepler, (0.0, 1.0), x).y

    assert res.y.jacobian == pytest.approx(jacobian(flow, KEPLER_X0), rel=1e-12, abs=1e-12)


# --- values identical to the plain run ---------------------------------------------------
@pytest.mark.req("3.5")
@pytest.mark.parametrize("cls", ADAPTIVE)
def test_values_and_trajectory_identical_to_plain_run(cls: Adaptive) -> None:
    solver = cls(rtol=1e-9, atol=1e-12)
    plain = solver.solve(kepler, (0.0, 5.0), KEPLER_X0)
    for order in (1, 2):
        tracked = solver.solve(kepler, (0.0, 5.0), variables(KEPLER_X0, order))
        assert isinstance(tracked.y, Gradient | Hessian)
        assert np.array_equal(tracked.y.value, plain.y)
        assert tracked.n_steps == plain.n_steps
        assert tracked.n_rejected == plain.n_rejected
        assert tracked.n_evaluations == plain.n_evaluations


@pytest.mark.req("3.5")
def test_rk4_values_identical_to_plain_run() -> None:
    solver = RungeKutta4(step=0.01)
    plain = solver.solve(kepler, (0.0, 1.0), KEPLER_X0)
    tracked = solver.solve(kepler, (0.0, 1.0), variables(KEPLER_X0))
    assert isinstance(tracked.y, Gradient)
    assert np.array_equal(tracked.y.value, plain.y)


# --- Hessian -------------------------------------------------------------------------------
@pytest.mark.req("3.4")
def test_hessian_second_order_of_decay() -> None:
    y0, k, tf = 2.0, 0.7, 1.5
    res = DormandPrince853(rtol=1e-12, atol=1e-14).solve(
        decay_with_k, (0.0, tf), variables([y0, k], order=2)
    )
    assert isinstance(res.y, Hessian)
    e = math.exp(-k * tf)
    # y(tf) = y0 exp(-k tf): d2/dy0^2 = 0, d2/dy0dk = -tf e, d2/dk^2 = tf^2 y0 e.
    expected = np.array([[0.0, -tf * e], [-tf * e, tf * tf * y0 * e]])
    assert res.y.second[0] == pytest.approx(expected, rel=1e-7, abs=1e-10)
    assert res.y.second[0] == pytest.approx(res.y.second[0].T, abs=1e-14)
    assert res.y.second[1] == pytest.approx(np.zeros((2, 2)), abs=1e-12)


@pytest.mark.req("3.4")
def test_hessian_second_order_matches_finite_difference_of_gradient() -> None:
    solver = DormandPrince853(rtol=1e-12, atol=1e-14)
    x0 = np.array([1.0, 0.0, 0.0, 0.0, 1.1, 0.2])
    res = solver.solve(kepler, (0.0, 1.0), variables(x0, order=2))
    assert isinstance(res.y, Hessian)
    h = 1e-5
    for j in (0, 4):
        plus, minus = x0.copy(), x0.copy()
        plus[j] += h
        minus[j] -= h
        gp = solver.solve(kepler, (0.0, 1.0), variables(plus)).y
        gm = solver.solve(kepler, (0.0, 1.0), variables(minus)).y
        assert isinstance(gp, Gradient) and isinstance(gm, Gradient)
        fd = (gp.deriv - gm.deriv) / (2 * h)  # shape (6, 6): d(dy_i/dx_l)/dx_j
        assert res.y.second[:, :, j] == pytest.approx(fd, rel=1e-5, abs=1e-6)


# --- derivative_error_control -----------------------------------------------------------
def stiff_sensitivity(t: float, s: Any) -> Any:
    """``y' = -p y`` for a large ``p``: derivatives decay on a faster scale than ``y``."""
    return lk.concat([-s[1:2] * s[0:1] * np.cos(5.0 * t), 0.0 * s[1:2]])


@pytest.mark.req("3.5")
def test_derivative_error_control_defaults_to_false() -> None:
    assert DormandPrince853().derivative_error_control is False
    assert DormandPrince54(derivative_error_control=True).derivative_error_control is True
    assert RungeKutta4(step=0.1).derivative_error_control is False


@pytest.mark.req("3.5")
def test_derivative_error_control_changes_steps_and_improves_derivatives() -> None:
    s0 = variables([1.0, 8.0])
    span = (0.0, 6.0)
    kwargs: dict[str, Any] = {"rtol": 1e-6, "atol": 1e-9}
    off = DormandPrince54(**kwargs).solve(stiff_sensitivity, span, s0)
    on = DormandPrince54(derivative_error_control=True, **kwargs).solve(stiff_sensitivity, span, s0)
    assert isinstance(off.y, Gradient) and isinstance(on.y, Gradient)
    reference = DormandPrince853(rtol=1e-13, atol=1e-15).solve(stiff_sensitivity, span, s0)
    assert isinstance(reference.y, Gradient)
    err_off = float(np.max(np.abs(off.y.deriv - reference.y.deriv)))
    err_on = float(np.max(np.abs(on.y.deriv - reference.y.deriv)))
    assert on.n_steps + on.n_rejected >= off.n_steps + off.n_rejected
    assert err_on <= err_off


@pytest.mark.req("3.5")
def test_derivative_error_control_on_without_derivative_state_is_unchanged() -> None:
    plain = DormandPrince853(rtol=1e-9, atol=1e-12)
    ctrl = DormandPrince853(rtol=1e-9, atol=1e-12, derivative_error_control=True)
    a = plain.solve(kepler, (0.0, 3.0), KEPLER_X0)
    b = ctrl.solve(kepler, (0.0, 3.0), KEPLER_X0)
    assert np.array_equal(a.y, b.y)
    assert a.n_steps == b.n_steps


@pytest.mark.req("3.5")
def test_nonfinite_derivative_ignored_by_default_but_rejected_when_controlled() -> None:
    def rhs(t: float, s: Any) -> Any:
        return -lk.sqrt(s * s)  # derivative of sqrt at 0 is non-finite once s reaches 0

    s0 = variables([0.0])
    # y' = -|y| from y = 0 stays at 0 and its derivative is non-finite from the first step.
    off = DormandPrince853().solve(rhs, (0.0, 1.0), s0)
    assert isinstance(off.y, Gradient)
    assert off.y.value[0] == 0.0
    assert off.n_rejected == 0
    with pytest.raises(ValueError, match="not finite"):
        DormandPrince853(derivative_error_control=True).solve(rhs, (0.0, 1.0), s0)


# --- results -------------------------------------------------------------------------------
@pytest.mark.req("3.4")
def test_result_with_derivatives_is_immutable_and_does_not_alias() -> None:
    s0 = variables([1.0, 0.5], order=2)
    res = DormandPrince54().solve(decay_with_k, (0.0, 1.0), s0)
    assert isinstance(res, ODEResult)
    assert isinstance(res.y, Hessian)
    for arr in (res.y.value, res.y.deriv, res.y.second):
        assert not arr.flags.writeable
    with pytest.raises(ValueError):
        res.y.deriv[0, 0] = 3.0
    # The initial state is untouched and its arrays stay writeable.
    assert s0.value.flags.writeable or s0.value is not res.y.value
    assert np.array_equal(s0.value, [1.0, 0.5])


@pytest.mark.req("3.4")
def test_zero_length_span_returns_derivative_state() -> None:
    res = DormandPrince54().solve(decay_with_k, (1.0, 1.0), variables([1.0, 0.5]))
    assert isinstance(res.y, Gradient)
    assert np.array_equal(res.y.deriv, np.eye(2))
    assert not res.y.deriv.flags.writeable


@pytest.mark.req("3.4")
def test_constant_rhs_with_derivative_state() -> None:
    res = DormandPrince54().solve(
        lambda t, y: np.array([1.0, 2.0]), (0.0, 1.0), variables([0.0, 0.0])
    )
    assert isinstance(res.y, Gradient)
    assert res.y.value == pytest.approx([1.0, 2.0])
    assert np.array_equal(res.y.deriv, np.eye(2))


@pytest.mark.req("3.4")
def test_plain_state_with_derivative_rhs_is_rejected() -> None:
    def rhs(t: float, y: Any) -> Any:
        return variables([1.0]) * y

    with pytest.raises(TypeError):
        DormandPrince54().solve(rhs, (0.0, 1.0), np.array([1.0]))


@pytest.mark.req("3.4")
def test_events_and_dense_remain_unsupported_with_derivatives() -> None:
    s0 = variables([1.0, 0.5])
    with pytest.raises(NotImplementedError):
        DormandPrince54().solve(decay_with_k, (0.0, 1.0), s0, dense=True)
    with pytest.raises(NotImplementedError):
        DormandPrince54().solve(decay_with_k, (0.0, 1.0), s0, events=[object()])
