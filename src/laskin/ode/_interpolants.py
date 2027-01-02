"""Dense-output interpolants and :class:`DenseSolution`.

Every accepted step stores one :class:`Segment`. On a step from ``t0`` with size ``h`` the
state at ``t0 + x * h`` is

    y(x) = y0 + sum_j w_j(x) * F_j,    w_j(x) = prod_{i <= j} (x if i is even else 1 - x),

where the coefficient vectors ``F_j`` depend on the method:

* ``F_0 = y1 - y0``, ``F_1 = h f0 - F_0``, ``F_2 = 2 F_0 - h (f0 + f1)`` give the cubic
  Hermite interpolant through ``(y0, f0)`` and ``(y1, f1)``. This is used for RK4.
* DP5(4) adds ``F_3 = h * sum(d_i k_i)``, the 4th-order continuous extension of Dormand and
  Prince, in the form used by Hairer, Norsett and Wanner, "Solving ODEs I", section II.6
  (``contd5`` in dopri5.f).
* DP8(5,3) adds ``F_3 .. F_6 = h * D k`` over 16 stages (the 12 of the method, the FSAL stage
  and three extra stages), the 7th-order extension of dop853.f.

The weights are linear in the coefficients, so derivative types need no special rule: the
value, first-derivative and second-derivative parts are interpolated independently.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction as Frac
from functools import cache
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from laskin.diff import Gradient, Hessian
from laskin.ode._kernels import _combine
from laskin.ode._tableaux import DP853_D, DP853_EXTRA_A, DP853_EXTRA_C

__all__ = ["DenseSolution", "Segment", "constant_segment", "power_segment", "step_segment"]

Vec = NDArray[np.float64]
DenseKind = Literal["hermite", "dp54", "dp853"]

# Dormand-Prince 5(4) continuous-extension weights of stages 1, 3, 4, 5, 6, 7 (stage 2 has
# weight zero). Hairer, Norsett and Wanner, "Solving ODEs I", 2nd ed., section II.6,
# coefficients d1, d3, ..., d7 of dopri5.f.
_DP54_D = tuple(
    float(x)
    for x in (
        Frac(-12715105075, 11282082432),
        Frac(0),
        Frac(87487479700, 32700410799),
        Frac(-10690763975, 1880347072),
        Frac(701980252875, 199316789632),
        Frac(-1453857185, 822651844),
        Frac(69997945, 29380423),
    )
)


@dataclass(frozen=True, slots=True)
class Segment:
    """One interpolation polynomial.

    Attributes:
        t_lo: Start of the valid interval (smaller time).
        t_hi: End of the valid interval (larger time). It may be shorter than the step
            that produced the polynomial.
        t_start: Time at which the step began.
        h: Signed step size of the original step.
        y_old: State at ``t_start``, one array per derivative order (value, first, second).
        coefficients: The vectors ``F_j``, one array of shape ``(n_coef, *component_shape)``
            per derivative order.
    """

    t_lo: float
    t_hi: float
    t_start: float
    h: float
    y_old: list[Vec]
    coefficients: list[Vec]


def _freeze(a: Any) -> Vec:
    out = np.array(a, dtype=np.float64, copy=True)
    out.flags.writeable = False
    return out


def _stage_parts(stages: Sequence[Any], state: Any) -> list[list[Vec]]:
    """Per-derivative-order arrays of every stage, laid out like ``state``."""
    ref = _parts_plain(state)
    out: list[list[Vec]] = []
    for s in stages:
        p = _parts_plain(s)
        if len(p) > len(ref):
            raise TypeError("derivative order of the right-hand side differs from the state")
        out.append([*p, *(np.zeros_like(r) for r in ref[len(p) :])])
    return out


def _parts_plain(x: Any) -> list[Vec]:
    if isinstance(x, Hessian):
        return [x.value, x.deriv, x.second]
    if isinstance(x, Gradient):
        return [x.value, x.deriv]
    return [np.asarray(x, dtype=np.float64)]


def step_segment(
    kind: DenseKind,
    rhs: Callable[[float, Any], Any],
    t: float,
    h: float,
    y: Any,
    y_new: Any,
    stages: Sequence[Any],
    f_new: Any,
) -> Segment:
    """Build the segment of one accepted step from ``t`` to ``t + h``.

    Args:
        kind: Interpolant: ``"hermite"``, ``"dp54"`` or ``"dp853"``.
        rhs: Right-hand side, used for the three extra ``"dp853"`` stages.
        t: Start time of the step.
        h: Signed step size.
        y: State at ``t``.
        y_new: State at ``t + h``.
        stages: Stage derivatives of the step, including the FSAL one for FSAL methods.
        f_new: Derivative at ``(t + h, y_new)``.
    """
    ks = list(stages)
    if kind == "dp853":
        for c, row in zip(DP853_EXTRA_C, DP853_EXTRA_A, strict=True):
            ks.append(rhs(t + c * h, y + h * _combine(row, ks)))
    y_parts = _parts_plain(y)
    new_parts = _parts_plain(y_new)
    k_parts = _stage_parts(ks, y)
    fn_parts = _stage_parts([f_new], y)[0]
    coefficients: list[Vec] = []
    for i, y0 in enumerate(y_parts):
        dy = new_parts[i] - y0
        f0 = k_parts[0][i]
        rows = [dy, h * f0 - dy, 2.0 * dy - h * (f0 + fn_parts[i])]
        if kind == "dp54":
            rows.append(h * _weighted(_DP54_D, k_parts, i, y0))
        elif kind == "dp853":
            rows.extend(h * _weighted(d, k_parts, i, y0) for d in DP853_D)
        coefficients.append(_freeze(np.stack(rows)))
    lo, hi = (t, t + h) if h > 0.0 else (t + h, t)
    return Segment(lo, hi, t, h, [_freeze(p) for p in y_parts], coefficients)


def _weighted(weights: Sequence[float], k_parts: list[list[Vec]], i: int, like: Vec) -> Vec:
    total = np.zeros_like(like)
    for w, k in zip(weights, k_parts, strict=False):
        if w != 0.0:
            total = total + w * k[i]
    return total


def constant_segment(t: float, y: Any) -> Segment:
    """Segment of a zero-length span: the constant state ``y`` at time ``t``."""
    y_parts = _parts_plain(y)
    coefficients = [_freeze(np.zeros((1, *p.shape))) for p in y_parts]
    return Segment(t, t, t, 0.0, [_freeze(p) for p in y_parts], coefficients)


@cache
def _power_to_basis(d: int) -> Vec:
    """Inverse of the matrix that maps ``F_0..F_(d-1)`` to power coefficients of ``x^1..x^d``.

    Column ``j`` holds the power-basis coefficients of ``w_j(x)``, which has degree ``j + 1``,
    so the matrix is upper triangular.
    """
    mat = np.zeros((d, d))
    w = np.array([0.0, 1.0])
    for j in range(d):
        if j > 0:
            w = np.polynomial.polynomial.polymul(w, [0.0, 1.0] if j % 2 == 0 else [1.0, -1.0])
        mat[: j + 1, j] = w[1 : j + 2]
    inv: Vec = np.asarray(np.linalg.inv(mat), dtype=np.float64)
    inv.flags.writeable = False
    return inv


def power_segment(t: float, h: float, y: Any, coefficients: Sequence[Any]) -> Segment:
    """Segment of the polynomial ``y(x) = y0 + sum_m c_m x^(m+1)`` of one step.

    Args:
        t: Start time of the step.
        h: Signed step size.
        y: State at ``t``.
        coefficients: The coefficients ``c_m`` of ``x^1, x^2, ...``, each a state-shaped array,
            ``Gradient`` or ``Hessian``.
    """
    y_parts = _parts_plain(y)
    c_parts = _stage_parts(list(coefficients), y)
    inv = _power_to_basis(len(c_parts))
    coef = [
        _freeze(np.tensordot(inv, np.stack([c[i] for c in c_parts]), axes=(1, 0)))
        for i in range(len(y_parts))
    ]
    lo, hi = (t, t + h) if h > 0.0 else (t + h, t)
    return Segment(lo, hi, t, h, [_freeze(p) for p in y_parts], coef)


def _weights(x: Vec, count: int) -> Vec:
    """Weights ``w_j(x)`` for ``j < count``, shape ``(len(x), count)``."""
    w = np.empty((x.size, count))
    acc = np.ones_like(x)
    for j in range(count):
        acc = acc * (x if j % 2 == 0 else 1.0 - x)
        w[:, j] = acc
    return w


class DenseSolution:
    """Continuous solution of an integration, valid over the whole integration span.

    Call it with a time or an array of times. A scalar time gives the state, shape ``(m,)``.
    An array of ``k`` times gives shape ``(k, m)``. If the integration carried derivatives,
    the result is a ``Gradient`` or ``Hessian`` with the time axis in front of the state axis.

    Attributes:
        t_min: Smallest time of the span.
        t_max: Largest time of the span.
    """

    __slots__ = ("_direction", "_edges", "_segments", "t_max", "t_min")

    t_min: float
    t_max: float
    _segments: tuple[Segment, ...]
    _direction: float
    _edges: Vec

    def __init__(self) -> None:
        raise TypeError("DenseSolution is created by the solvers, not directly")

    @classmethod
    def _from_segments(cls, segments: Sequence[Segment], direction: float) -> DenseSolution:
        """Build a solution from segments given in integration order."""
        if len(segments) == 0:
            raise ValueError("a dense solution needs at least one segment")
        ordered = list(segments) if direction > 0.0 else list(reversed(segments))
        self = object.__new__(cls)
        self._segments = tuple(ordered)
        self._direction = 1.0 if direction > 0.0 else -1.0
        edges = [s.t_lo for s in ordered]
        edges.append(ordered[-1].t_hi)
        self._edges = np.array(edges, dtype=np.float64)
        self.t_min = float(edges[0])
        self.t_max = float(edges[-1])
        return self

    def __call__(
        self, t: ArrayLike, *, side: Literal["after", "before"] = "after"
    ) -> Vec | Gradient | Hessian:
        """State at time ``t``.

        Args:
            t: A scalar time or a 1-D array of times, in any order.
            side: At a time where one segment ends and the next begins, ``"after"`` returns
                the later one in the direction of integration and ``"before"`` the earlier
                one. The two differ only across a state reset.

        Raises:
            ValueError: If a time is outside ``[t_min, t_max]`` or not finite, if ``t`` has
                more than one dimension, or if ``side`` is invalid.
        """
        if side not in ("after", "before"):
            raise ValueError(f"side must be 'after' or 'before', got {side!r}")
        times = np.asarray(t, dtype=np.float64)
        if times.ndim > 1:
            raise ValueError(f"t must be a scalar or a 1-D array, received shape {times.shape}")
        scalar = times.ndim == 0
        flat = times.reshape(-1)
        if not bool(np.all((flat >= self.t_min) & (flat <= self.t_max))):
            raise ValueError(
                f"time outside the integration span [{self.t_min}, {self.t_max}] or not finite"
            )
        later = (side == "after") == (self._direction > 0.0)
        last = len(self._segments) - 1
        idx = np.searchsorted(self._edges, flat, side="right" if later else "left") - 1
        idx = np.clip(idx, 0, last)

        first = self._segments[0]
        out = [np.empty((flat.size, *p.shape)) for p in first.y_old]
        for s in np.unique(idx):
            seg = self._segments[int(s)]
            mask = idx == s
            x = np.zeros(int(mask.sum())) if seg.h == 0.0 else (flat[mask] - seg.t_start) / seg.h
            for c, coef in enumerate(seg.coefficients):
                w = _weights(x, coef.shape[0])
                out[c][mask] = seg.y_old[c] + np.tensordot(w, coef, axes=(1, 0))
        if scalar:
            out = [o[0] for o in out]
        if len(out) == 1:
            return out[0]
        if len(out) == 2:
            return Gradient(out[0], out[1])
        return Hessian(out[0], out[1], out[2])
