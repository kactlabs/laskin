"""laskin.special: special functions with one consistent interface.

Gamma, beta, error functions, Bessel functions, Legendre functions (including fully
normalized associated Legendre functions), Jacobi elliptic functions, Legendre elliptic
integrals and Carlson elliptic integrals. All wrap ``scipy.special`` except the normalized
Legendre functions, which are own code. Gamma, the error functions and the associated
Legendre functions also accept ``Gradient`` and ``Hessian``. Inputs broadcast like NumPy,
scalars return floats, and a domain error, pole or overflow raises ``ValueError`` instead
of returning NaN or infinity.

Elliptic convention: the Jacobi functions and Legendre integrals take the parameter
``m = k**2``, never the modulus ``k``. Carlson forms take neither.
"""
from laskin.special._basic import beta, betaln, erf, erfc, erfcinv, erfinv, gamma, gammaln
from laskin.special._bessel import bessel_i, bessel_j, bessel_k, bessel_y
from laskin.special._carlson import carlson_rc, carlson_rd, carlson_rf, carlson_rg, carlson_rj
from laskin.special._elliptic import ellipe, ellipeinc, ellipj, ellipk, ellipkinc
from laskin.special._legendre import assoc_legendre_p, assoc_legendre_pnorm, legendre_p

__all__ = [
    "assoc_legendre_p",
    "assoc_legendre_pnorm",
    "bessel_i",
    "bessel_j",
    "bessel_k",
    "bessel_y",
    "beta",
    "betaln",
    "carlson_rc",
    "carlson_rd",
    "carlson_rf",
    "carlson_rg",
    "carlson_rj",
    "ellipe",
    "ellipeinc",
    "ellipj",
    "ellipk",
    "ellipkinc",
    "erf",
    "erfc",
    "erfcinv",
    "erfinv",
    "gamma",
    "gammaln",
    "legendre_p",
]
