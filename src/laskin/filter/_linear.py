"""Linear Kalman filter."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from laskin.errors import DimensionError, SingularMatrixError
from laskin.filter._types import GaussianState, Measurement, UpdateResult

__all__ = ["LinearKalmanFilter"]

Matrix = NDArray[np.float64]
MatrixOrFunction = Matrix | Callable[[float, float], Matrix]


def _symmetrize(p: Matrix) -> Matrix:
    out: Matrix = (p + p.T) / 2.0
    return out


def _square(a: Any, context: str) -> Matrix:
    arr: Matrix = np.asarray(a, dtype=float)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise DimensionError(
            (arr.shape[0],) * 2 if arr.ndim else (0, 0), arr.shape, context=context
        )
    return arr


def gate_limit(gate: float | None, size: int) -> float | None:
    """Convert a gate probability to a chi-squared limit for ``size`` degrees of freedom."""
    if gate is None:
        return None
    return float(stats.chi2.ppf(gate, size))


def check_gate(gate: float | None) -> None:
    """Raise ``ValueError`` unless ``gate`` is ``None`` or strictly between 0 and 1."""
    if gate is not None and not 0.0 < gate < 1.0:
        raise ValueError(f"gate must be a probability strictly between 0 and 1, got {gate}")


def joseph_update(
    state: GaussianState,
    measurement: Measurement,
    h: Matrix,
    predicted: Matrix,
    gate: float | None,
) -> UpdateResult:
    """Gated Kalman update in Joseph form, given ``H`` and the predicted measurement."""
    n = state.mean.shape[0]
    m = measurement.value.shape[0]
    r = measurement.noise
    p = state.covariance
    innovation: Matrix = np.asarray(measurement.value - predicted, dtype=np.float64)
    ph_t = p @ h.T
    s = _symmetrize(h @ ph_t + r)
    try:
        s_inv_y = np.linalg.solve(s, innovation)
        gain: Matrix = np.asarray(np.linalg.solve(s, ph_t.T).T, dtype=np.float64)
    except np.linalg.LinAlgError as exc:
        raise SingularMatrixError("innovation covariance is singular") from exc
    nis = float(innovation @ s_inv_y)
    limit = gate_limit(gate, m)
    if limit is not None and nis > limit:
        return UpdateResult(state, innovation, s, nis, accepted=False)
    i_kh = np.eye(n) - gain @ h
    cov = _symmetrize(i_kh @ p @ i_kh.T + gain @ r @ gain.T)
    new_state = GaussianState(t=state.t, mean=state.mean + gain @ innovation, covariance=cov)
    return UpdateResult(new_state, innovation, s, nis, accepted=True)


class LinearKalmanFilter:
    """Kalman filter for a linear transition and linear measurements.

    Args:
        transition: State transition matrix ``F`` of shape ``(n, n)``, or a function
            ``(t0, t1) -> F``.
        process_noise: Process noise covariance ``Q`` of shape ``(n, n)``, or a function
            ``(t0, t1) -> Q``.
        gate: Probability in ``(0, 1)``. A measurement whose normalized innovation
            squared exceeds the chi-squared quantile of this probability, for the
            measurement size, is skipped. ``None`` disables gating.

    The update uses the Joseph form, and every covariance is symmetrized with
    ``P = (P + P.T) / 2``.
    """

    def __init__(
        self,
        transition: MatrixOrFunction,
        process_noise: MatrixOrFunction,
        *,
        gate: float | None = None,
    ) -> None:
        check_gate(gate)
        self._n: int | None = None
        for name, item in (("transition", transition), ("process_noise", process_noise)):
            if not callable(item):
                mat = _square(item, name)
                if self._n is not None and mat.shape[0] != self._n:
                    raise DimensionError((self._n, self._n), mat.shape, context=name)
                self._n = mat.shape[0]
        self._transition = transition
        self._process_noise = process_noise
        self.gate = gate

    @staticmethod
    def _resolve(item: MatrixOrFunction, t0: float, t1: float, n: int, context: str) -> Matrix:
        mat: Matrix = np.asarray(item(t0, t1) if callable(item) else item, dtype=float)
        if mat.shape != (n, n):
            raise DimensionError((n, n), mat.shape, context=context)
        return mat

    def predict(self, state: GaussianState, t: float) -> GaussianState:
        """Propagate ``state`` to time ``t``."""
        return self.predict_with_jacobian(state, t)[0]

    def predict_with_jacobian(self, state: GaussianState, t: float) -> tuple[GaussianState, Matrix]:
        """Propagate ``state`` to time ``t`` and also return the transition matrix ``F``."""
        n = state.mean.shape[0]
        f = self._resolve(self._transition, state.t, t, n, "transition")
        q = self._resolve(self._process_noise, state.t, t, n, "process_noise")
        mean = f @ state.mean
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
        h: Matrix = np.asarray(measurement.model, dtype=float)
        if h.shape != (m, n):
            raise DimensionError((m, n), h.shape, context="measurement model")
        return joseph_update(state, measurement, h, h @ state.mean, self.gate)
