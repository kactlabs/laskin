"""Unscented Kalman filter with scaled sigma points."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from laskin.errors import DimensionError, SingularMatrixError
from laskin.filter._linear import Matrix, _square, _symmetrize, check_gate, gate_limit
from laskin.filter._types import GaussianState, Measurement, UpdateResult

__all__ = ["UnscentedKalmanFilter"]

NoiseSpec = Matrix | Callable[[float, float], Matrix]


def _sqrt_factor(cov: Matrix, context: str) -> Matrix:
    """Return ``L`` with ``L @ L.T == cov`` for a symmetric positive semi-definite ``cov``.

    Uses an eigendecomposition so that singular but valid covariances are accepted.
    Raises ``SingularMatrixError`` when ``cov`` is not finite or has a negative
    eigenvalue beyond rounding error.
    """
    if not np.all(np.isfinite(cov)):
        raise SingularMatrixError(f"{context} covariance is not finite")
    sym = _symmetrize(cov)
    try:
        w, v = np.linalg.eigh(sym)
    except np.linalg.LinAlgError as exc:
        raise SingularMatrixError(f"{context} covariance cannot be factorized") from exc
    tol = cov.shape[0] * np.finfo(np.float64).eps * max(float(np.max(np.abs(w))), 1e-300)
    if float(w.min()) < -tol:
        raise SingularMatrixError(
            f"{context} covariance is not positive semi-definite "
            f"(smallest eigenvalue {float(w.min()):.3e})",
            rank=int(np.sum(w > tol)),
        )
    factor: Matrix = v * np.sqrt(np.clip(w, 0.0, None))
    return factor


class UnscentedKalmanFilter:
    """Unscented Kalman filter using scaled sigma points (Van der Merwe).

    Args:
        transition: Function ``(t0, x, t1) -> x1`` on plain arrays.
        process_noise: Process noise covariance ``Q`` of shape ``(n, n)``, or a function
            ``(t0, t1) -> Q``.
        gate: Probability in ``(0, 1)``. A measurement whose normalized innovation
            squared exceeds the chi-squared quantile of this probability, for the
            measurement size, is skipped. ``None`` disables gating.
        alpha: Spread of the sigma points around the mean, in ``(0, 1]``. Default ``1.0``,
            which keeps all weights well conditioned. Small values such as ``1e-3`` give
            large, cancelling weights and lose precision.
        beta: Prior knowledge of the distribution used in the zeroth covariance weight.
            Default ``2.0``, which is optimal for Gaussian states.
        kappa: Secondary scaling parameter. Default ``0.0``. Must satisfy
            ``n + kappa > 0`` for a state of size ``n``.

    With ``lambda = alpha**2 * (n + kappa) - n``, there are ``2n + 1`` sigma points.
    Mean weights are ``lambda / (n + lambda)`` for the centre and
    ``1 / (2 (n + lambda))`` for the others. The covariance weight of the centre adds
    ``1 - alpha**2 + beta``.

    Measurements use ``Measurement.model``, a function from state to predicted
    measurement, or a constant ``H`` matrix. ``Measurement.jacobian`` is ignored.
    Every covariance is symmetrized. A covariance that is not positive semi-definite
    raises ``SingularMatrixError``.
    """

    def __init__(
        self,
        transition: Callable[[float, Matrix, float], Matrix],
        process_noise: NoiseSpec,
        *,
        gate: float | None = None,
        alpha: float = 1.0,
        beta: float = 2.0,
        kappa: float = 0.0,
    ) -> None:
        check_gate(gate)
        if not callable(transition):
            raise TypeError("transition must be callable as (t0, x, t1)")
        if not callable(process_noise):
            _square(process_noise, "process_noise")
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        self._transition = transition
        self._process_noise = process_noise
        self.gate = gate
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.kappa = float(kappa)

    def _weights(self, n: int) -> tuple[Matrix, Matrix, float]:
        """Return mean weights, covariance weights and the scale ``n + lambda``."""
        scale = self.alpha**2 * (n + self.kappa)
        if not scale > 0.0:
            raise ValueError(f"n + kappa must be positive, got n={n}, kappa={self.kappa}")
        lam = scale - n
        wm = np.full(2 * n + 1, 0.5 / scale)
        wc = wm.copy()
        wm[0] = lam / scale
        wc[0] = wm[0] + 1.0 - self.alpha**2 + self.beta
        return wm, wc, scale

    def _sigma_points(self, state: GaussianState, scale: float) -> Matrix:
        n = state.mean.shape[0]
        root = np.sqrt(scale) * _sqrt_factor(state.covariance, "state")
        points: Matrix = np.empty((2 * n + 1, n))
        points[0] = state.mean
        points[1 : n + 1] = state.mean + root.T
        points[n + 1 :] = state.mean - root.T
        return points

    def predict(self, state: GaussianState, t: float) -> GaussianState:
        """Propagate ``state`` to time ``t``."""
        n = state.mean.shape[0]
        wm, wc, scale = self._weights(n)
        points = self._sigma_points(state, scale)
        moved: Matrix = np.empty_like(points)
        for i, x in enumerate(points):
            y = np.asarray(self._transition(state.t, x, t), dtype=np.float64)
            if y.shape != (n,):
                raise DimensionError((n,), y.shape, context="transition")
            moved[i] = y
        q: Matrix = np.asarray(
            self._process_noise(state.t, t)
            if callable(self._process_noise)
            else self._process_noise,
            dtype=np.float64,
        )
        if q.shape != (n, n):
            raise DimensionError((n, n), q.shape, context="process_noise")
        mean: Matrix = wm @ moved
        d = moved - mean
        cov = _symmetrize((wc[:, None] * d).T @ d + q)
        return GaussianState(t=t, mean=mean, covariance=cov)

    def update(self, state: GaussianState, measurement: Measurement) -> UpdateResult:
        """Fold ``measurement`` into ``state``.

        Returns the innovation, its covariance and the normalized innovation squared.
        When the gate rejects the measurement, ``state`` is returned unchanged and
        ``accepted`` is ``False``.
        """
        n = state.mean.shape[0]
        m = measurement.value.shape[0]
        wm, wc, scale = self._weights(n)
        points = self._sigma_points(state, scale)
        model = measurement.model
        z_pts: Matrix = np.empty((points.shape[0], m))
        if callable(model):
            for i, x in enumerate(points):
                z = np.asarray(model(x), dtype=np.float64)
                if z.shape != (m,):
                    raise DimensionError((m,), z.shape, context="measurement model")
                z_pts[i] = z
        else:
            h = np.asarray(model, dtype=np.float64)
            if h.shape != (m, n):
                raise DimensionError((m, n), h.shape, context="measurement model")
            z_pts = points @ h.T
        predicted: Matrix = wm @ z_pts
        dz = z_pts - predicted
        dx = points - state.mean
        s = _symmetrize((wc[:, None] * dz).T @ dz + measurement.noise)
        pxz: Matrix = (wc[:, None] * dx).T @ dz
        innovation: Matrix = np.asarray(measurement.value - predicted, dtype=np.float64)
        try:
            s_inv_y = np.linalg.solve(s, innovation)
            gain: Matrix = np.asarray(np.linalg.solve(s, pxz.T).T, dtype=np.float64)
        except np.linalg.LinAlgError as exc:
            raise SingularMatrixError("innovation covariance is singular") from exc
        nis = float(innovation @ s_inv_y)
        limit = gate_limit(self.gate, m)
        if limit is not None and nis > limit:
            return UpdateResult(state, innovation, s, nis, accepted=False)
        cov = _symmetrize(state.covariance - gain @ s @ gain.T)
        new_state = GaussianState(t=state.t, mean=state.mean + gain @ innovation, covariance=cov)
        return UpdateResult(new_state, innovation, s, nis, accepted=True)
