"""Unit tests for the SciPy-backed special functions (task 20.1, Requirement 14.1)."""
from __future__ import annotations

import inspect
import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import scipy.special as sp

import laskin.special as special
from laskin.special import (
    assoc_legendre_p,
    bessel_i,
    bessel_j,
    bessel_k,
    bessel_y,
    beta,
    betaln,
    carlson_rc,
    carlson_rd,
    carlson_rf,
    carlson_rg,
    carlson_rj,
    ellipe,
    ellipeinc,
    ellipj,
    ellipk,
    ellipkinc,
    erf,
    erfc,
    erfcinv,
    erfinv,
    gamma,
    gammaln,
    legendre_p,
)

ELLIPTIC: list[Callable[..., Any]] = [ellipj, ellipk, ellipe, ellipkinc, ellipeinc]
CARLSON: list[Callable[..., Any]] = [carlson_rc, carlson_rd, carlson_rf, carlson_rg, carlson_rj]


def _name(f: Callable[..., Any]) -> str:
    return f.__name__


# --- Requirement 14.1: the argument convention is stated in every elliptic docstring ---------


@pytest.mark.req("14.1")
@pytest.mark.parametrize("func", ELLIPTIC, ids=_name)
def test_legendre_and_jacobi_docstrings_state_parameter_convention(
    func: Callable[..., Any],
) -> None:
    doc = inspect.getdoc(func) or ""
    assert "Convention:" in doc
    assert "parameter" in doc
    assert "m = k**2" in doc
    assert "not the modulus" in doc


@pytest.mark.req("14.1")
@pytest.mark.parametrize("func", CARLSON, ids=_name)
def test_carlson_docstrings_state_no_modulus_or_parameter(func: Callable[..., Any]) -> None:
    doc = inspect.getdoc(func) or ""
    assert "Convention:" in doc
    assert "no modulus" in doc
    assert "m = k**2" in doc


@pytest.mark.req("14.1")
def test_every_elliptic_public_name_is_covered_by_a_convention_test() -> None:
    names = {n for n in special.__all__ if n.startswith(("ellip", "carlson_"))}
    assert names == {f.__name__ for f in ELLIPTIC + CARLSON}


@pytest.mark.req("14.1")
def test_parameter_convention_matches_modulus_squared() -> None:
    k = 0.6
    # K(k) with modulus k equals K(m) with parameter m = k**2.
    assert ellipk(k**2) == pytest.approx(1.7507538029157526, rel=1e-14)
    assert ellipk(0.5) == pytest.approx(1.8540746773013719, rel=1e-14)
    assert ellipe(0.5) == pytest.approx(1.3506438810476755, rel=1e-14)
    # Passing the modulus by mistake gives a different answer.
    assert ellipk(k) != pytest.approx(ellipk(k**2))


@pytest.mark.req("14.1")
def test_jacobi_limits() -> None:
    u = 0.7
    sn, cn, dn, ph = ellipj(u, 0.0)
    assert (sn, cn, dn, ph) == pytest.approx((math.sin(u), math.cos(u), 1.0, u))
    sn, cn, dn, _ = ellipj(u, 1.0)
    assert (sn, cn, dn) == pytest.approx((math.tanh(u), 1 / math.cosh(u), 1 / math.cosh(u)))


@pytest.mark.req("14.1")
def test_incomplete_integrals_reduce_to_complete() -> None:
    m = 0.3
    assert ellipkinc(math.pi / 2, m) == pytest.approx(ellipk(m), rel=1e-14)
    assert ellipeinc(math.pi / 2, m) == pytest.approx(ellipe(m), rel=1e-14)


@pytest.mark.req("14.1")
def test_carlson_matches_legendre_forms() -> None:
    m = 0.4
    # K(m) = R_F(0, 1 - m, 1), E(m) = 2 R_G(0, 1 - m, 1)
    assert carlson_rf(0.0, 1 - m, 1.0) == pytest.approx(ellipk(m), rel=1e-14)
    assert 2 * carlson_rg(0.0, 1 - m, 1.0) == pytest.approx(ellipe(m), rel=1e-14)
    assert carlson_rc(1.0, 1.0) == pytest.approx(1.0)
    assert carlson_rd(1.0, 1.0, 1.0) == pytest.approx(1.0)
    assert carlson_rj(1.0, 1.0, 1.0, 1.0) == pytest.approx(1.0)


@pytest.mark.req("14.1")
def test_parameter_above_one_raises() -> None:
    with pytest.raises(ValueError, match="ellipk"):
        ellipk(1.5)


@pytest.mark.req("14.1")
def test_ellipk_at_singularity_raises() -> None:
    with pytest.raises(ValueError, match="ellipk"):
        ellipk(1.0)


# --- Gamma, beta, error functions -------------------------------------------------------------


@pytest.mark.req("14.1")
def test_gamma_beta_values() -> None:
    assert gamma(5.0) == pytest.approx(24.0)
    assert gamma(0.5) == pytest.approx(math.sqrt(math.pi))
    assert gammaln(10.0) == pytest.approx(math.lgamma(10.0))
    assert beta(2.0, 3.0) == pytest.approx(1 / 12)
    assert betaln(2.0, 3.0) == pytest.approx(math.log(1 / 12))


@pytest.mark.req("14.1")
def test_gamma_pole_and_overflow_raise() -> None:
    with pytest.raises(ValueError, match="gamma"):
        gamma(0.0)
    with pytest.raises(ValueError, match="gamma"):
        gamma(-3.0)
    with pytest.raises(ValueError, match="gamma"):
        gamma(200.0)


@pytest.mark.req("14.1")
def test_error_functions() -> None:
    assert erf(0.5) == pytest.approx(math.erf(0.5))
    assert erfc(0.5) == pytest.approx(math.erfc(0.5))
    assert erfinv(erf(0.3)) == pytest.approx(0.3)
    assert erfcinv(erfc(0.3)) == pytest.approx(0.3)
    assert erf(float("inf")) == 1.0
    with pytest.raises(ValueError, match="erfinv"):
        erfinv(1.5)


# --- Bessel and Legendre ----------------------------------------------------------------------


@pytest.mark.req("14.1")
def test_bessel_values() -> None:
    assert bessel_j(0.0, 1.0) == pytest.approx(0.7651976865579666)
    assert bessel_y(1.0, 2.0) == pytest.approx(sp.yv(1.0, 2.0))
    assert bessel_i(0.5, 1.0) == pytest.approx(sp.iv(0.5, 1.0))
    assert bessel_k(2.0, 3.0) == pytest.approx(sp.kv(2.0, 3.0))
    with pytest.raises(ValueError, match="bessel_y"):
        bessel_y(0.0, -1.0)


@pytest.mark.req("14.1")
def test_legendre_values() -> None:
    assert legendre_p(2, 0.5) == pytest.approx(-0.125)
    assert assoc_legendre_p(2, 1, 0.5) == pytest.approx(-1.5 * 0.5 * math.sqrt(0.75) * 2)
    assert assoc_legendre_p(2, -1, 0.5) == pytest.approx(-assoc_legendre_p(2, 1, 0.5) / 6)
    with pytest.raises(ValueError, match="assoc_legendre_p"):
        assoc_legendre_p(2, 3, 0.5)
    with pytest.raises(ValueError, match="assoc_legendre_p"):
        assoc_legendre_p(2, 1, 1.5)
    with pytest.raises(ValueError, match="legendre_p"):
        legendre_p(-1, 0.5)
    with pytest.raises(ValueError, match="legendre_p"):
        legendre_p(1.5, 0.5)


# --- Shapes and non-finite handling -----------------------------------------------------------


@pytest.mark.req("14.1")
def test_scalar_in_scalar_out_and_array_broadcast() -> None:
    assert isinstance(gamma(3.0), float)
    out = bessel_j(np.array([0.0, 1.0]), np.array([[1.0], [2.0]]))
    assert np.shape(out) == (2, 2)
    sn, cn, dn, ph = ellipj(np.linspace(0, 1, 5), 0.3)
    assert np.shape(sn) == np.shape(cn) == np.shape(dn) == np.shape(ph) == (5,)


@pytest.mark.req("14.1")
def test_nan_input_raises() -> None:
    with pytest.raises(ValueError, match="erf"):
        erf(float("nan"))
