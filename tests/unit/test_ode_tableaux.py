"""Unit tests for the Butcher tableaux and the generic step kernel (task 6.1)."""

from __future__ import annotations

import math
from collections.abc import Callable
from itertools import pairwise

import numpy as np
import pytest
from numpy.typing import NDArray

from laskin.ode._kernels import rk_step
from laskin.ode._tableaux import DORMAND_PRINCE_54, DORMAND_PRINCE_853, RUNGE_KUTTA_4, Tableau

Vec = NDArray[np.float64]
ALL = [RUNGE_KUTTA_4, DORMAND_PRINCE_54, DORMAND_PRINCE_853]
ADAPTIVE = [DORMAND_PRINCE_54, DORMAND_PRINCE_853]


def _full_a(tab: Tableau) -> Vec:
    """Strictly lower triangular s x s matrix A."""
    s = tab.stages
    a = np.zeros((s, s))
    for i, row in enumerate(tab.a):
        a[i + 1, : i + 1] = row
    return a


def _rel(x: float, y: float) -> float:
    return abs(x - y) / max(1.0, abs(y))


# --- structure ---------------------------------------------------------------------------


@pytest.mark.req("3.3")
def test_stage_counts_and_flags() -> None:
    assert (RUNGE_KUTTA_4.stages, RUNGE_KUTTA_4.order, RUNGE_KUTTA_4.fsal) == (4, 4, False)
    assert (DORMAND_PRINCE_54.stages, DORMAND_PRINCE_54.order, DORMAND_PRINCE_54.fsal) == (
        6,
        5,
        True,
    )
    assert (DORMAND_PRINCE_853.stages, DORMAND_PRINCE_853.order) == (12, 8)
    assert DORMAND_PRINCE_853.fsal
    assert RUNGE_KUTTA_4.e is None


@pytest.mark.req("3.3")
def test_invalid_tableau_is_rejected() -> None:
    with pytest.raises(ValueError, match="rows"):
        Tableau(name="bad", order=1, a=((0.5,),), b=(1.0,), c=(0.0,), fsal=False)


# --- order conditions -----------------------------------------------------------------------


@pytest.mark.req("3.3")
@pytest.mark.parametrize("tab", ALL, ids=lambda t: t.name)
def test_row_sum_condition(tab: Tableau) -> None:
    a = _full_a(tab)
    np.testing.assert_allclose(a.sum(axis=1), tab.c, atol=1e-15)


@pytest.mark.req("3.3")
@pytest.mark.parametrize("tab", ALL, ids=lambda t: t.name)
def test_order_conditions_up_to_order_four(tab: Tableau) -> None:
    """The eight rooted-tree conditions for orders 1 to 4 (Butcher)."""
    a, b, c = _full_a(tab), np.asarray(tab.b), np.asarray(tab.c)
    tol = 1e-14
    assert _rel(b.sum(), 1.0) < tol
    assert _rel(b @ c, 1 / 2) < tol
    assert _rel(b @ c**2, 1 / 3) < tol
    assert _rel(b @ (a @ c), 1 / 6) < tol
    assert _rel(b @ c**3, 1 / 4) < tol
    assert _rel(b @ (c * (a @ c)), 1 / 8) < tol
    assert _rel(b @ (a @ c**2), 1 / 12) < tol
    assert _rel(b @ (a @ (a @ c)), 1 / 24) < tol


@pytest.mark.req("3.3")
@pytest.mark.parametrize("tab", [DORMAND_PRINCE_54, DORMAND_PRINCE_853], ids=lambda t: t.name)
def test_order_five_conditions(tab: Tableau) -> None:
    """The nine rooted-tree conditions of order 5."""
    a, b, c = _full_a(tab), np.asarray(tab.b), np.asarray(tab.c)
    ac = a @ c
    tol = 1e-13
    assert _rel(b @ c**4, 1 / 5) < tol
    assert _rel(b @ (c**2 * ac), 1 / 10) < tol
    assert _rel(b @ (ac**2), 1 / 20) < tol
    assert _rel(b @ (c * (a @ c**2)), 1 / 15) < tol
    assert _rel(b @ (a @ c**3), 1 / 20) < tol
    assert _rel(b @ (c * (a @ ac)), 1 / 30) < tol
    assert _rel(b @ (a @ (c * ac)), 1 / 40) < tol
    assert _rel(b @ (a @ (a @ c**2)), 1 / 60) < tol
    assert _rel(b @ (a @ (a @ ac)), 1 / 120) < tol


@pytest.mark.req("3.3")
@pytest.mark.parametrize("tab", ADAPTIVE, ids=lambda t: t.name)
def test_quadrature_conditions_up_to_the_stated_order(tab: Tableau) -> None:
    """Weights integrate c**(k-1) exactly for k up to the order (necessary for that order)."""
    b, c = np.asarray(tab.b), np.asarray(tab.c)
    for k in range(1, tab.order + 1):
        assert _rel(b @ c ** (k - 1), 1 / k) < 1e-13, k


@pytest.mark.req("3.3")
@pytest.mark.parametrize("tab", ADAPTIVE, ids=lambda t: t.name)
def test_error_weights_annihilate_low_order_quadrature(tab: Tableau) -> None:
    """The embedded weights b - e have the embedded order, so e kills c**(k-1) up to it."""
    assert tab.e is not None
    e = np.asarray(tab.e)
    assert e.size == tab.stages + 1  # FSAL stage included
    c = np.append(np.asarray(tab.c), 1.0)
    assert abs(e.sum()) < 1e-14
    for k in range(2, tab.error_order + 1):
        assert abs(e @ c ** (k - 1)) < 1e-13, k


@pytest.mark.req("3.3")
def test_dp853_has_second_error_estimate() -> None:
    tab = DORMAND_PRINCE_853
    assert tab.e is not None and tab.e3 is not None
    e3, c = np.asarray(tab.e3), np.append(np.asarray(tab.c), 1.0)
    assert abs(e3.sum()) < 1e-14
    for k in range(2, 4):
        assert abs(e3 @ c ** (k - 1)) < 1e-13, k
    assert DORMAND_PRINCE_54.e3 is None


# --- the kernel -----------------------------------------------------------------------------


def _decay(_t: float, y: Vec) -> Vec:
    return -y


def _integrate(tab: Tableau, rhs: Callable[[float, Vec], Vec], y0: Vec, t1: float, n: int) -> Vec:
    h, t, y = t1 / n, 0.0, y0
    for _ in range(n):
        out = rk_step(rhs, t, y, h, rhs(t, y), tab.a, tab.b, tab.c)
        y, t = out.y_new, t + h
    return y


@pytest.mark.req("3.3")
def test_rk4_single_step_is_the_taylor_polynomial() -> None:
    h = 0.3
    y0 = np.array([2.0])
    out = rk_step(_decay, 0.0, y0, h, _decay(0.0, y0), *RUNGE_KUTTA_4.arrays())
    expected = 2.0 * (1 - h + h**2 / 2 - h**3 / 6 + h**4 / 24)
    assert out.y_new[0] == pytest.approx(expected, rel=1e-14)
    assert out.err is None and out.err3 is None and out.f_new is None
    assert len(out.k) == 4


@pytest.mark.req("3.3")
@pytest.mark.parametrize(("tab", "evals"), [(DORMAND_PRINCE_54, 6), (DORMAND_PRINCE_853, 12)])
def test_fsal_and_evaluation_count(tab: Tableau, evals: int) -> None:
    calls: list[float] = []

    def rhs(t: float, y: Vec) -> Vec:
        calls.append(t)
        return -y

    y0 = np.array([1.0, 2.0])
    f0 = rhs(0.0, y0)
    calls.clear()
    out = rk_step(rhs, 0.0, y0, 0.1, f0, *tab.arrays())
    assert len(calls) == evals  # stages 2..s plus the FSAL evaluation
    assert out.f_new is not None
    np.testing.assert_allclose(out.f_new, -out.y_new, rtol=1e-15)
    assert calls[-1] == pytest.approx(0.1)
    assert len(out.k) == evals + 1
    assert out.err is not None and out.err.shape == y0.shape


@pytest.mark.req("3.3")
@pytest.mark.parametrize("tab", ALL, ids=lambda t: t.name)
def test_exact_for_polynomial_of_degree_below_order(tab: Tableau) -> None:
    """y' = (order-1) t**(order-2) times a vector, so y = t**(order-1) * vector is exact."""
    p = tab.order - 1

    def rhs(t: float, y: Vec) -> Vec:
        return p * t ** (p - 1) * np.array([1.0, -2.0]) + 0.0 * y

    y = _integrate(tab, rhs, np.zeros(2), 1.0, 1)
    np.testing.assert_allclose(y, np.array([1.0, -2.0]), atol=1e-13)


@pytest.mark.req("3.3")
@pytest.mark.parametrize(
    ("tab", "n0"), [(RUNGE_KUTTA_4, 8), (DORMAND_PRINCE_54, 8), (DORMAND_PRINCE_853, 2)]
)
def test_observed_convergence_order(tab: Tableau, n0: int) -> None:
    """y' = y cos t has the solution exp(sin t); halving h cuts the error by 2**order."""

    def rhs(t: float, y: Vec) -> Vec:
        return y * math.cos(t)

    exact = math.exp(math.sin(2.0))
    errs = [abs(_integrate(tab, rhs, np.array([1.0]), 2.0, n0 * 2**i)[0] - exact) for i in range(3)]
    for coarse, fine in pairwise(errs):
        assert math.log2(coarse / fine) == pytest.approx(tab.order, abs=0.6)


@pytest.mark.req("3.3")
@pytest.mark.parametrize("tab", ADAPTIVE, ids=lambda t: t.name)
def test_error_estimate_tracks_true_error(tab: Tableau) -> None:
    """The estimate is of the right size, and is zero for a problem the method solves exactly."""

    def rhs(t: float, y: Vec) -> Vec:
        return y * math.cos(t)

    h, y0 = 0.4, np.array([1.0])
    out = rk_step(rhs, 0.0, y0, h, rhs(0.0, y0), *tab.arrays())
    assert out.err is not None
    true_err = abs(out.y_new[0] - math.exp(math.sin(h)))
    assert abs(out.err[0]) > 0.0
    # estimate bounds the error of the lower-order solution, so it exceeds the true error
    assert abs(out.err[0]) > true_err
    zero = rk_step(lambda _t, y: 0.0 * y + 1.0, 0.0, y0, h, np.ones(1), *tab.arrays())
    assert zero.err is not None and abs(zero.err[0]) < 1e-15


@pytest.mark.req("3.3")
def test_dp853_returns_both_error_vectors() -> None:
    tab = DORMAND_PRINCE_853

    def rhs(t: float, y: Vec) -> Vec:
        return y * math.cos(t)

    y0 = np.array([1.0, 2.0])
    out = rk_step(rhs, 0.0, y0, 0.5, rhs(0.0, y0), *tab.arrays())
    assert out.err is not None and out.err3 is not None
    assert out.err.shape == out.err3.shape == y0.shape
    assert np.all(np.abs(out.err3) > 0.0)
