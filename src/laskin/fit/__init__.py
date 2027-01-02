"""laskin.fit."""

from laskin.fit._curves import harmonic_fit, polynomial_fit
from laskin.fit._linear import FitResult, Prior, linear_least_squares
from laskin.fit._nonlinear import least_squares

__all__ = [
    "FitResult",
    "Prior",
    "harmonic_fit",
    "least_squares",
    "linear_least_squares",
    "polynomial_fit",
]
