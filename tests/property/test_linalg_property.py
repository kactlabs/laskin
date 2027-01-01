"""Property 3: linear solves reproduce the right-hand side.

**Property 3: Linear solves reproduce the right-hand side.**
**Validates: Requirements 1.1, 1.3**

For a well-conditioned ``A`` and any ``b``, ``A @ solve(A, b)`` equals ``b``. For
``Gradient`` input the derivative of ``A @ solve(A, b)``, that is ``dA x + A dx``,
equals the derivative ``db`` of the right-hand side.

Generators and tolerances
-------------------------
``A = U diag(s) V^T`` with random orthogonal ``U``, ``V`` and singular values spread in
``[1, kappa]`` with ``kappa <= 100``, so ``cond(A) = kappa`` exactly. Entries of ``b`` and
of all derivative arrays are in ``[-10, 10]``. Derivative arrays of ``A`` and ``b`` are
arbitrary (not tied to a function), which is valid because the derivative rule is linear
in them.

Tolerances are relative to the scale of the compared quantity,
``atol = 1e-11 * max(1, |b|_max)``. The expected residual is about
``kappa * eps * |A| |x|`` with ``kappa <= 100``, ``eps = 2.2e-16`` and ``|A| |x| <= 1e3``,
that is about ``2e-11`` worst case, and is usually far smaller, so the bound is not loosened
beyond what the conditioning bound implies.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from laskin.diff import Gradient
from laskin.linalg import solve

Array = NDArray[np.float64]

_SETTINGS = settings(max_examples=200, deadline=None)
_RTOL_SCALE = 1e-11


def _well_conditioned(rng: np.random.Generator, m: int, kappa: float) -> Array:
    """Random ``m x m`` matrix with 2-norm condition number ``kappa``."""
    u, _ = np.linalg.qr(rng.standard_normal((m, m)))
    v, _ = np.linalg.qr(rng.standard_normal((m, m)))
    s = np.empty(m)
    s[0] = 1.0
    if m > 1:
        s[1] = kappa
        s[2:] = rng.uniform(1.0, kappa, m - 2)
    return np.asarray((u * s) @ v.T)


def _uniform(rng: np.random.Generator, *shape: int) -> Array:
    return rng.uniform(-10.0, 10.0, shape)


def _assert_close(actual: Array, expected: Array) -> None:
    scale = max(1.0, float(np.max(np.abs(expected))))
    err = float(np.max(np.abs(actual - expected)))
    assert err <= _RTOL_SCALE * scale, f"max error {err:.3g} exceeds {_RTOL_SCALE * scale:.3g}"


_sizes = st.integers(1, 6)
_kappas = st.floats(1.0, 100.0)
_seeds = st.integers(0, 2**32 - 1)
_columns = st.one_of(st.none(), st.integers(1, 3))
_params = st.integers(1, 3)


def _rhs_shape(m: int, cols: int | None) -> tuple[int, ...]:
    return (m,) if cols is None else (m, cols)


# Feature: laskin, Property 3
@pytest.mark.req("1.1")
@given(m=_sizes, kappa=_kappas, seed=_seeds, cols=_columns)
@_SETTINGS
def test_plain_solve_reproduces_rhs(m: int, kappa: float, seed: int, cols: int | None) -> None:
    rng = np.random.default_rng(seed)
    a = _well_conditioned(rng, m, kappa)
    b = _uniform(rng, *_rhs_shape(m, cols))
    x = solve(a, b)
    assert type(x) is np.ndarray
    assert x.shape == b.shape
    _assert_close(a @ x, b)


# Feature: laskin, Property 3
@pytest.mark.req("1.1")
@pytest.mark.req("1.3")
@given(m=_sizes, kappa=_kappas, seed=_seeds, cols=_columns, n=_params)
@_SETTINGS
def test_gradient_solve_reproduces_rhs_and_derivative(
    m: int, kappa: float, seed: int, cols: int | None, n: int
) -> None:
    rng = np.random.default_rng(seed)
    a_val = _well_conditioned(rng, m, kappa)
    b_shape = _rhs_shape(m, cols)
    b_val = _uniform(rng, *b_shape)
    a = Gradient(a_val, _uniform(rng, m, m, n))
    b = Gradient(b_val, _uniform(rng, *b_shape, n))
    x: Any = solve(a, b)
    assert isinstance(x, Gradient)
    assert x.value.shape == b_val.shape
    prod: Any = a @ x
    assert isinstance(prod, Gradient)
    # Value: A x = b.
    _assert_close(prod.value, b_val)
    # Derivative: d(A x) = dA x + A dx must equal db.
    assert prod.deriv.shape == b.deriv.shape
    _assert_close(prod.deriv, b.deriv)


# Feature: laskin, Property 3
@pytest.mark.req("1.3")
@given(m=_sizes, kappa=_kappas, seed=_seeds, n=_params)
@_SETTINGS
def test_gradient_solve_with_plain_matrix_or_rhs(m: int, kappa: float, seed: int, n: int) -> None:
    """Mixed input: only ``b`` or only ``A`` carries derivatives."""
    rng = np.random.default_rng(seed)
    a_val = _well_conditioned(rng, m, kappa)
    b_val = _uniform(rng, m)
    a = Gradient(a_val, _uniform(rng, m, m, n))
    b = Gradient(b_val, _uniform(rng, m, n))

    x_b: Any = solve(a_val, b)
    prod_b: Any = a_val @ x_b
    _assert_close(prod_b.value, b_val)
    _assert_close(prod_b.deriv, b.deriv)

    x_a: Any = solve(a, b_val)
    prod_a: Any = a @ x_a
    _assert_close(prod_a.value, b_val)
    _assert_close(prod_a.deriv, np.zeros((m, n)))
