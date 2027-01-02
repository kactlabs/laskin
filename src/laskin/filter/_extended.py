"""Extended Kalman filter with automatic Jacobians."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray

from laskin.diff import Gradient, variables
from laskin.errors import DimensionError
from laskin.filter._linear import Matrix, _square, _symmetrize, check_gate, joseph_update
from laskin.filter._types import GaussianState, Measurement, UpdateResult

__all__ = ["ExtendedKalmanFilter"]

NoiseSpec = NDArray[np.float64] | Callable[[float, float], NDArray[np.float64]]


def _value_and_jacobian(
    f: Callable[[Any], Any], x: Matrix, size: int, context: str
) -> tuple[Matrix, Matrix]:
    """Evaluate ``f`` on seeded variables and return the value and its ``(size, n)`` Jacobian.

    A result that does not depend on ``x`` (a plain array) has a zero Jacobian.
    """
    n = x.shape[0]
    out = f(variables(x))
    if isinstance(out, Gradient):
        value = np.asarray(out.value, dtype=np.float64)
        jac = np.asarray(out.deriv, dtype=np.float64)
    else:
        value = np.asarray(out, dtype=np.float64)
        jac = np.zeros((*value.shape, n))
    if value.shape != (size,):
        raise DimensionError((size,), value.shape, context=context)
    return value, jac


class ExtendedKalmanFilter:
    """Extended Kalman filter for nonlinear transitions and measurements.

    Args:
        transition: Function ``(t0, x, t1) -> x1``. It may call an ODE solver. When no
            Jacobian is given, ``x`` is a :class:`laskin.diff.Gradient` seeded with
            :func:`laskin.diff.variables`, so the function must use ``laskin`` operations
            and return the propagated state, for example ``ODEResult.y``.
        process_noise: Process noise covariance ``Q`` of shape ``(n, n)``, or a function
            ``(t0, t1) -> Q``.
        gate: Probability in ``(0, 1)``. A measurement whose normalized innovation
            squared exceeds the chi-squared quantile of this probability, for the
            measurement size, is skipped. ``None`` disables gating.
        transition_jacobian: Optional function ``(t0, x, t1) -> F`` of shape ``(n, n)``.
            When given, ``transition`` receives plain arrays.

    Measurements use ``Measurement.model``, a function from state to predicted
    measurement (or a constant ``H`` matrix), and optionally ``Measurement.jacobian``.
    The update uses the Joseph form and every covariance is symmetrized.
    """

    def __init__(
        self,
        transition: Callable[[float, Any, float], Any],
        process_noise: NoiseSpec,
        *,
        gate: float | None = None,
        transition_jacobian: Callable[[float, Matrix, float], Matrix] | None = None,
    ) -> None:
        check_gate(gate)
        if not callable(transition):
            raise TypeError("transition must be callable as (t0, x, t1)")
        if not callable(process_noise):
            _square(process_noise, "process_noise")
        self._transition = transition
        self._process_noise = process_noise
        self._transition_jacobian = transition_jacobian
        self.gate = gate

    def predict(self, state: GaussianState, t: float) -> GaussianState:
        """Propagate ``state`` to time ``t``."""
        return self.predict_with_jacobian(state, t)[0]

    def predict_with_jacobian(self, state: GaussianState, t: float) -> tuple[GaussianState, Matrix]:
        """Propagate ``state`` to time ``t`` and also return the transition Jacobian ``F``."""
        n = state.mean.shape[0]
        if self._transition_jacobian is None:
            mean, f = _value_and_jacobian(
                lambda x: self._transition(state.t, x, t), state.mean, n, "transition"
            )
        else:
            mean = np.asarray(self._transition(state.t, state.mean, t), dtype=np.float64)
            if mean.shape != (n,):
                raise DimensionError((n,), mean.shape, context="transition")
            f = np.asarray(self._transition_jacobian(state.t, state.mean, t), dtype=np.float64)
        if f.shape != (n, n):
            raise DimensionError((n, n), f.shape, context="transition Jacobian")
        q: Matrix = np.asarray(
            self._process_noise(state.t, t)
            if callable(self._process_noise)
            else self._process_noise,
            dtype=np.float64,
        )
        if q.shape != (n, n):
            raise DimensionError((n, n), q.shape, context="process_noise")
        cov = _symmetrize(f @ state.covariance @ f.T + q)
        return GaussianState(t=t, mean=mean, covariance=cov), f

    def update(self, state: GaussianState, measurement: Measurement) -> UpdateResult:
        """Fold ``measurement`` into ``state``.

        Returns the innovation, its covariance and the normalized innovation squared.
        When the gate rejects the measurement, ``state`` is returned unchanged and
        ``accepted`` is ``False``.
        """
        n = state.mean.shape[0]
        m = measurement.value.shape[0]
        model = measurement.model
        if callable(model):
            if measurement.jacobian is None:
                predicted, h = _value_and_jacobian(model, state.mean, m, "measurement model")
            else:
                predicted = np.asarray(model(state.mean), dtype=np.float64)
                if predicted.shape != (m,):
                    raise DimensionError((m,), predicted.shape, context="measurement model")
                h = np.asarray(measurement.jacobian(state.mean), dtype=np.float64)
        else:
            h = np.asarray(model, dtype=np.float64)
            if h.shape != (m, n):
                raise DimensionError((m, n), h.shape, context="measurement model")
            predicted = h @ state.mean
        if h.shape != (m, n):
            raise DimensionError((m, n), h.shape, context="measurement Jacobian")
        return joseph_update(state, measurement, h, predicted, self.gate)
