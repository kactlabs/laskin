"""Data types shared by the Kalman filters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from laskin.errors import DimensionError

__all__ = ["GaussianState", "Measurement", "UpdateResult"]


@dataclass(frozen=True, slots=True)
class GaussianState:
    """A Gaussian estimate at a time.

    Attributes:
        t: Time of the estimate.
        mean: State mean, shape ``(n,)``.
        covariance: State covariance, shape ``(n, n)``.
    """

    t: float
    mean: NDArray[np.float64]
    covariance: NDArray[np.float64]

    def __post_init__(self) -> None:
        mean = np.asarray(self.mean, dtype=float)
        cov = np.asarray(self.covariance, dtype=float)
        if mean.ndim != 1:
            raise DimensionError((mean.size,), mean.shape, context="mean")
        n = mean.shape[0]
        if cov.shape != (n, n):
            raise DimensionError((n, n), cov.shape, context="covariance")
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "covariance", cov)


@dataclass(frozen=True, slots=True)
class Measurement:
    """A measurement with its noise and model.

    Attributes:
        t: Time of the measurement.
        value: Measured vector, shape ``(m,)``.
        noise: Measurement noise covariance, shape ``(m, m)``.
        model: Measurement model. For the linear filter, the observation matrix
            of shape ``(m, n)``. For the extended and unscented filters, a function
            from state to predicted measurement.
        jacobian: Optional function from state to the ``(m, n)`` Jacobian of ``model``,
            used by the extended filter. When ``None``, it is computed automatically.
    """

    t: float
    value: NDArray[np.float64]
    noise: NDArray[np.float64]
    model: Any
    jacobian: Any = None

    def __post_init__(self) -> None:
        value = np.asarray(self.value, dtype=float)
        noise = np.asarray(self.noise, dtype=float)
        if value.ndim != 1:
            raise DimensionError((value.size,), value.shape, context="value")
        m = value.shape[0]
        if noise.shape != (m, m):
            raise DimensionError((m, m), noise.shape, context="noise")
        object.__setattr__(self, "value", value)
        object.__setattr__(self, "noise", noise)


@dataclass(frozen=True, slots=True)
class UpdateResult:
    """Outcome of a measurement update.

    Attributes:
        state: Updated state, or the unchanged input state when rejected.
        innovation: Measured minus predicted value, shape ``(m,)``.
        innovation_covariance: Covariance of the innovation, shape ``(m, m)``.
        nis: Normalized innovation squared.
        accepted: ``False`` when the measurement failed the gate and was skipped.
    """

    state: GaussianState
    innovation: NDArray[np.float64]
    innovation_covariance: NDArray[np.float64]
    nis: float
    accepted: bool
