"""Rauch-Tung-Striebel smoother for the linear and extended Kalman filters."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from laskin.errors import DimensionError, SingularMatrixError
from laskin.filter._types import GaussianState

__all__ = ["SmootherResult", "rts_smooth", "smooth"]

Matrix = NDArray[np.float64]


class _Predictor(Protocol):
    def predict_with_jacobian(
        self, state: GaussianState, t: float
    ) -> tuple[GaussianState, Matrix]: ...


@dataclass(frozen=True, slots=True)
class SmootherResult:
    """Smoothed estimates, one per filtered state, in the same order.

    Attributes:
        states: Smoothed :class:`GaussianState` values. The last one equals the
            last filtered state.
    """

    states: tuple[GaussianState, ...]


def rts_smooth(
    filtered: Sequence[GaussianState],
    predicted: Sequence[GaussianState],
    transitions: Sequence[Matrix],
) -> SmootherResult:
    """Run the Rauch-Tung-Striebel backward pass.

    Args:
        filtered: Filtered states ``x_k|k`` for ``k = 0..N``.
        predicted: Predicted states ``x_(k+1)|k``, one per step (``N`` items).
        transitions: Transition matrices (or Jacobians) ``F_k`` of each step (``N`` items).

    Returns:
        The smoothed states. Covariances are symmetrized.

    Raises:
        DimensionError: If the sequences or matrices have inconsistent shapes.
        SingularMatrixError: If a predicted covariance is singular.
    """
    count = len(filtered)
    if count == 0:
        raise DimensionError((1,), (0,), context="filtered")
    if len(predicted) != count - 1:
        raise DimensionError((count - 1,), (len(predicted),), context="predicted")
    if len(transitions) != count - 1:
        raise DimensionError((count - 1,), (len(transitions),), context="transitions")
    n = filtered[0].mean.shape[0]
    for s in filtered:
        if s.mean.shape != (n,):
            raise DimensionError((n,), s.mean.shape, context="filtered")
    for s in predicted:
        if s.mean.shape != (n,):
            raise DimensionError((n,), s.mean.shape, context="predicted")
    fs = [np.asarray(f, dtype=np.float64) for f in transitions]
    for f in fs:
        if f.shape != (n, n):
            raise DimensionError((n, n), f.shape, context="transitions")

    smoothed = [filtered[-1]]
    for k in range(count - 2, -1, -1):
        cur, pred, nxt, f = filtered[k], predicted[k], smoothed[0], fs[k]
        try:
            # gain C = P_k F^T P_pred^-1, computed as (P_pred^-1 F P_k)^T
            gain: Matrix = np.asarray(
                np.linalg.solve(pred.covariance, f @ cur.covariance).T, dtype=np.float64
            )
        except np.linalg.LinAlgError as exc:
            raise SingularMatrixError(f"predicted covariance at step {k + 1} is singular") from exc
        if not np.all(np.isfinite(gain)):
            raise SingularMatrixError(f"predicted covariance at step {k + 1} is singular")
        mean = cur.mean + gain @ (nxt.mean - pred.mean)
        cov = cur.covariance + gain @ (nxt.covariance - pred.covariance) @ gain.T
        cov = (cov + cov.T) / 2.0
        smoothed.insert(0, GaussianState(t=cur.t, mean=mean, covariance=cov))
    return SmootherResult(states=tuple(smoothed))


def smooth(predictor: _Predictor, filtered: Sequence[GaussianState]) -> SmootherResult:
    """Smooth a sequence of filtered states with a :class:`LinearKalmanFilter` or
    :class:`ExtendedKalmanFilter`.

    The filter's ``predict_with_jacobian`` supplies each predicted state and transition
    matrix, so ``predictor`` must be the filter that produced ``filtered``. Each state must
    be the filtered estimate at its time, after any measurement update at that time.

    Raises:
        DimensionError: If the states have inconsistent shapes.
        SingularMatrixError: If a predicted covariance is singular.
    """
    predicted: list[GaussianState] = []
    transitions: list[Matrix] = []
    for cur, nxt in pairwise(filtered):
        pred, f = predictor.predict_with_jacobian(cur, nxt.t)
        predicted.append(pred)
        transitions.append(f)
    return rts_smooth(filtered, predicted, transitions)
