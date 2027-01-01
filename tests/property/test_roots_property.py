"""Property 5: bracketed roots stay bracketed.

**Property 5: Bracketed roots stay bracketed.**
**Validates: Requirements 6.1, 6.3**

For any continuous function with a sign change on ``[a, b]``, ``bisect``, ``brent`` and
``bracketing_brent`` return a root inside ``[a, b]`` on the requested side
(``Side.LEFT``, ``Side.RIGHT`` or ``Side.ANY``).

Generators and tolerances
-------------------------
Two function families, both continuous:

* single root: ``f(x) = s (x - r) h(x)`` with ``h(x) = 1 + c sin(k x)^2 > 0``. The only root
  is ``r``, so the side can be checked against the exact root.
* cubic: ``f(x) = s (x - r1)(x - r2)(x - r3)`` with ``a`` and ``b`` chosen so that the sign
  changes. Several roots may lie in ``[a, b]``; the checks use only the returned bracket.

``s`` is ``+1`` or ``-1``. The end points ``a``, ``b`` are passed in either order.
``xtol = 1e-9``, the default-scale tolerance; no tolerance is loosened. "Side" means that
the returned ``x`` is the lower (``LEFT``) or upper (``RIGHT``) end of the final bracket,
which must contain a sign change and have width at most ``xtol + 4 eps max(|lo|, |hi|)``.
For the single-root family the exact root lies in that bracket, so ``LEFT`` gives
``x <= r`` and ``RIGHT`` gives ``x >= r``.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from laskin.roots import RootResult, Side, bisect, bracketing_brent, brent

_SETTINGS = settings(max_examples=200, deadline=None)
_XTOL = 1e-9
_EPS = float(np.finfo(float).eps)

Method = Callable[..., RootResult]
_METHODS: dict[str, Method] = {
    "bisect": bisect,
    "brent": brent,
    "bracketing_brent": bracketing_brent,
}

_method = st.sampled_from(sorted(_METHODS))
_side = st.sampled_from(list(Side))
_sign = st.sampled_from([-1.0, 1.0])
_coord = st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False)


def _check_bracket(
    res: RootResult, a: float, b: float, side: Side, f: Callable[[float], float]
) -> None:
    lo_end, hi_end = min(a, b), max(a, b)
    assert res.bracket is not None
    lo, hi = res.bracket
    # Inside [a, b].
    assert lo_end <= lo <= hi <= hi_end
    assert lo_end <= res.x <= hi_end
    # The final bracket still contains a sign change (or a zero) and is narrow.
    assert f(lo) * f(hi) <= 0.0
    assert hi - lo <= _XTOL + 4.0 * _EPS * max(abs(lo), abs(hi))
    # Requested side.
    if side is Side.LEFT:
        assert res.x == lo
    elif side is Side.RIGHT:
        assert res.x == hi
    else:
        assert res.x in (lo, hi)
    assert res.f == f(res.x)


@pytest.mark.req("6.1")
@pytest.mark.req("6.3")
@given(
    method=_method,
    side=_side,
    s=_sign,
    r=_coord,
    left=st.floats(min_value=0.01, max_value=30.0),
    right=st.floats(min_value=0.01, max_value=30.0),
    c=st.floats(min_value=0.0, max_value=5.0),
    k=st.floats(min_value=0.1, max_value=5.0),
    swap=st.booleans(),
)
@_SETTINGS
def test_property5_single_root_stays_bracketed_on_requested_side(
    method: str,
    side: Side,
    s: float,
    r: float,
    left: float,
    right: float,
    c: float,
    k: float,
    swap: bool,
) -> None:
    """Property 5: a single-root function; the root is in [a, b] on the requested side."""

    def f(x: float) -> float:
        return s * (x - r) * (1.0 + c * math.sin(k * x) ** 2)

    a, b = r - left, r + right
    if swap:
        a, b = b, a
    assume(f(a) != 0.0 and f(b) != 0.0)

    res = _METHODS[method](f, a, b, xtol=_XTOL, max_iter=400, side=side)

    _check_bracket(res, a, b, side, f)
    assert res.bracket is not None
    lo, hi = res.bracket
    assert lo <= r <= hi
    if side is Side.LEFT:
        assert res.x <= r
    elif side is Side.RIGHT:
        assert res.x >= r


@pytest.mark.req("6.1")
@pytest.mark.req("6.3")
@given(
    method=_method,
    side=_side,
    s=_sign,
    roots=st.lists(_coord, min_size=3, max_size=3),
    a=_coord,
    b=_coord,
)
@_SETTINGS
def test_property5_cubic_with_sign_change_stays_bracketed(
    method: str,
    side: Side,
    s: float,
    roots: list[float],
    a: float,
    b: float,
) -> None:
    """Property 5: a cubic with several roots; the result stays inside [a, b], on the side."""
    r1, r2, r3 = roots

    def f(x: float) -> float:
        return s * (x - r1) * (x - r2) * (x - r3)

    fa, fb = f(a), f(b)
    assume(fa * fb < 0.0)
    assume(abs(a - b) > 1e-3)

    res = _METHODS[method](f, a, b, xtol=_XTOL, max_iter=400, side=side)

    _check_bracket(res, a, b, side, f)
