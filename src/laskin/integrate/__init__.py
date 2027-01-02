"""laskin.integrate: quadrature with error estimates.

Trapezoid, Simpson, Romberg (own code), Gauss-Legendre (NumPy nodes), adaptive
Gauss-Kronrod (SciPy QUADPACK) and Lebedev rules on the sphere (SciPy tables).
"""
from laskin.integrate._adaptive import adaptive_gauss_kronrod
from laskin.integrate._fixed import gauss_legendre, simpson, trapezoid
from laskin.integrate._lebedev import LEBEDEV_ORDERS, lebedev_integrate, lebedev_rule
from laskin.integrate._result import QuadratureResult
from laskin.integrate._romberg import romberg

__all__ = [
    "LEBEDEV_ORDERS",
    "QuadratureResult",
    "adaptive_gauss_kronrod",
    "gauss_legendre",
    "lebedev_integrate",
    "lebedev_rule",
    "romberg",
    "simpson",
    "trapezoid",
]
