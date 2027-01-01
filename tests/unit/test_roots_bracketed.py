"""Unit tests for bracketed root finding (task 4.1)."""

from __future__ import annotations

import math
from collections.abc import Callable

import pytest

from laskin.errors import BracketError, ConvergenceError
from laskin.roots import RootResult, Side, bisect, bracketing_brent, brent, find_bracket

METHODS = [bisect, brent, bracketing_brent]
SQRT2 = math.sqrt(2.0)


def _bracket(res: RootResult) -> tuple[float, float]:
    assert res.bracket is not None
    return res.bracket


def _sq(x: float) -> float:
    return x * x - 2.0


@pytest.mark.req("6.1")
@pytest.mark.parametrize("method", METHODS)
def test_converges_within_tolerance(method: Callable[..., RootResult]) -> None:
    res = method(_sq, 0.0, 2.0, xtol=1e-12)
    assert abs(res.x - SQRT2) < 1e-11
    lo, hi = _bracket(res)
    assert hi - lo <= 1e-11
    assert lo <= SQRT2 + 1e-15 and hi >= SQRT2 - 1e-15


@pytest.mark.req("6.1")
@pytest.mark.parametrize("method", METHODS)
def test_reversed_interval_and_endpoint_root(method: Callable[..., RootResult]) -> None:
    res = method(_sq, 2.0, 0.0)
    assert abs(res.x - SQRT2) < 1e-11
    exact = method(lambda x: x - 1.0, 1.0, 3.0)
    assert exact.x == 1.0
    assert exact.f == 0.0
    assert exact.evaluations == 1


@pytest.mark.req("6.1")
@pytest.mark.parametrize("order", [2, 3, 4, 7])
def test_bracketing_brent_orders(order: int) -> None:
    res = bracketing_brent(math.cos, 0.0, 3.0, order=order)
    assert abs(res.x - math.pi / 2) < 1e-11
    assert res.evaluations < 40


@pytest.mark.req("6.1")
def test_bracketing_brent_rejects_low_order() -> None:
    with pytest.raises(ValueError, match="order"):
        bracketing_brent(_sq, 0.0, 2.0, order=1)


@pytest.mark.req("6.1")
@pytest.mark.parametrize("method", [brent, bracketing_brent])
def test_fewer_evaluations_than_bisection_on_smooth_function(
    method: Callable[..., RootResult],
) -> None:
    assert method(_sq, 0.0, 2.0).evaluations < bisect(_sq, 0.0, 2.0).evaluations


@pytest.mark.req("6.1")
@pytest.mark.parametrize("method", [brent, bracketing_brent])
def test_falls_back_to_bisection_on_poor_progress(method: Callable[..., RootResult]) -> None:
    # Extremely flat then steep: pure interpolation crawls; the bracket must still halve.
    res = method(lambda x: x**41 - 1e-3, 0.0, 10.0, max_iter=200)
    assert abs(res.x - 1e-3 ** (1 / 41)) < 1e-11
    assert res.iterations <= 3 * 45


@pytest.mark.req("6.1")
@pytest.mark.parametrize("method", METHODS)
def test_step_discontinuity_keeps_valid_bracket(method: Callable[..., RootResult]) -> None:
    res = method(lambda x: -1.0 if x < 0.3 else 1.0, 0.0, 1.0)
    lo, hi = _bracket(res)
    assert lo < 0.3 <= hi
    assert hi - lo <= 1e-11


@pytest.mark.req("6.1")
@pytest.mark.parametrize("method", METHODS)
def test_no_convergence_raises(method: Callable[..., RootResult]) -> None:
    with pytest.raises(ConvergenceError) as info:
        method(_sq, 0.0, 2.0, xtol=1e-14, max_iter=3)
    assert info.value.iterations == 3
    assert info.value.best_estimate.bracket is not None


@pytest.mark.req("6.2")
@pytest.mark.parametrize("method", METHODS)
def test_no_sign_change_raises_bracket_error(method: Callable[..., RootResult]) -> None:
    with pytest.raises(BracketError) as info:
        method(_sq, 2.0, 3.0)
    assert info.value.interval == (2.0, 3.0)
    assert info.value.values == (2.0, 7.0)
    assert isinstance(info.value, ValueError)


@pytest.mark.req("6.2")
def test_invalid_arguments() -> None:
    with pytest.raises(ValueError, match="finite"):
        brent(_sq, 0.0, math.inf)
    with pytest.raises(ValueError, match="xtol"):
        brent(_sq, 0.0, 2.0, xtol=0.0)
    with pytest.raises(ValueError, match="max_iter"):
        brent(_sq, 0.0, 2.0, max_iter=0)
    with pytest.raises(ValueError, match="non-finite"):
        brent(lambda x: math.nan, 0.0, 2.0)


@pytest.mark.req("6.3")
@pytest.mark.parametrize("method", METHODS)
def test_side_selects_bracket_end(method: Callable[..., RootResult]) -> None:
    left = method(_sq, 0.0, 2.0, side=Side.LEFT)
    right = method(_sq, 0.0, 2.0, side=Side.RIGHT)
    any_ = method(_sq, 0.0, 2.0, side=Side.ANY)
    assert left.x == _bracket(left)[0]
    assert right.x == _bracket(right)[1]
    assert left.f < 0.0 < right.f
    assert left.x <= SQRT2 + 1e-15 and right.x >= SQRT2 - 1e-15
    assert abs(any_.f) <= min(abs(left.f), abs(right.f))


@pytest.mark.req("6.3")
@pytest.mark.parametrize("method", METHODS)
def test_side_on_decreasing_function(method: Callable[..., RootResult]) -> None:
    left = method(lambda x: 2.0 - x * x, 0.0, 2.0, side=Side.LEFT)
    right = method(lambda x: 2.0 - x * x, 0.0, 2.0, side=Side.RIGHT)
    assert left.x <= right.x
    assert left.f > 0.0 > right.f


@pytest.mark.req("6.1")
def test_find_bracket_expands_and_feeds_solver() -> None:
    a, b = find_bracket(lambda x: x - 50.0, 0.0)
    assert a <= 50.0 <= b
    assert brent(lambda x: x - 50.0, a, b).x == pytest.approx(50.0)
    assert find_bracket(lambda x: x - 1.0, 1.0) == (1.0, 1.0)


@pytest.mark.req("6.2")
def test_find_bracket_respects_limits_and_fails() -> None:
    with pytest.raises(BracketError):
        find_bracket(lambda x: x - 50.0, 0.0, lower=-1.0, upper=10.0)
    with pytest.raises(BracketError):
        find_bracket(lambda x: x * x + 1.0, 0.0, max_iter=5)
    with pytest.raises(ValueError, match="lower"):
        find_bracket(lambda x: x, 5.0, upper=1.0)
