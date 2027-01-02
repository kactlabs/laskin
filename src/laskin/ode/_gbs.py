"""Gragg-Bulirsch-Stoer extrapolation method.

One step of size ``H`` runs the modified midpoint rule with ``2, 4, 6, ...`` substeps and
extrapolates the results in ``h^2`` (Aitken-Neville). The error of row ``j`` is the difference of
its last two entries. Convergence is tested in rows ``k - 1`` to ``k + 1`` around a target row
``k``, which moves with the work per unit step (see :class:`_GBSStepper`). This follows Hairer,
Norsett and Wanner, "Solving Ordinary Differential Equations I", 2nd ed., section II.9. The
kernels are in :mod:`laskin.ode._kernels`.

Dense output is a polynomial of degree 5 through the value and derivative at the start, the
middle and the end of the step. The middle value is extrapolated in the same table, using the
smoothed midpoint of each row. The step is rejected if the degree-5 polynomial and the degree-4
polynomial without the middle derivative differ by more than the tolerance at a quarter and
three quarters of the step, so the interpolant is as accurate as the step.
"""

from __future__ import annotations

import math
from typing import Any, Final

import numpy as np
from numpy.typing import ArrayLike, NDArray

from laskin.ode._interpolants import Segment, power_segment
from laskin.ode._kernels import StepOutput, _combine, extrapolate, midpoint_row
from laskin.ode._solver import (
    _Adaptive,
    _all_finite,
    _Context,
    _error_inputs,
    _Stepper,
    _Trial,
)

__all__ = ["GraggBulirschStoer"]

Vec = NDArray[np.float64]

_MAX_ROWS_LIMIT: Final = 12
# Step and order selection constants of Hairer, Norsett and Wanner, section II.9 (and odex.f).
_SAFETY_1: Final = 0.94
_SAFETY_2: Final = 0.65
_FAC_MIN: Final = 0.02
_FAC_MAX: Final = 4.0
_DECREASE: Final = 0.8
_INCREASE: Final = 0.9
# A rejected step is retried with at most this fraction of its size.
_REJECT: Final = 0.7
_INTERPOLANT_EXPONENT: Final = 1.0 / 5.0
_CHECK_POINTS: Final = (0.25, 0.75)


_Rows = tuple[tuple[float, ...], ...]


def _rows(a: Vec) -> _Rows:
    return tuple(tuple(float(v) for v in row) for row in a)


def _hermite_inverses() -> tuple[_Rows, _Rows]:
    """Inverses of the systems that give the power coefficients of the two interpolants.

    Unknowns are the coefficients ``c_1..c_5`` of ``x^1..x^5`` (the constant is the start
    state). Rows: derivative at 0, value and derivative at 1/2, value and derivative at 1.
    The quartic drops the derivative at 1/2.
    """

    def value(x: float, n: int) -> list[float]:
        return [x**m for m in range(1, n + 1)]

    def slope(x: float, n: int) -> list[float]:
        return [m * x ** (m - 1) for m in range(1, n + 1)]

    quintic = np.array([slope(0.0, 5), value(0.5, 5), slope(0.5, 5), value(1.0, 5), slope(1.0, 5)])
    quartic = np.array([slope(0.0, 4), value(0.5, 4), value(1.0, 4), slope(1.0, 4)])
    return _rows(np.linalg.inv(quintic)), _rows(np.linalg.inv(quartic))


_INV5, _INV4 = _hermite_inverses()


def _no_segment(f_new: Any) -> Segment:
    raise AssertionError("a rejected step has no dense segment")


class _GBSStepper:
    """One Gragg-Bulirsch-Stoer step with order and step-size selection.

    The target row ``k`` and the step follow the strategy of Hairer, Norsett and Wanner,
    "Solving ODEs I", 2nd ed., section II.9 ("order and step size control"): convergence is
    tested in rows ``k - 1``, ``k`` and ``k + 1``, the optimal step of row ``j`` is
    ``H * 0.94 * (0.65 / err_j) ** (1 / (2 j - 1))`` bounded to ``[H / 50, 4 H]``, and the
    next row is the one with the least work per unit step ``A_j / H_j``, where ``A_j`` is
    the number of evaluations up to row ``j``.
    """

    def __init__(self, ctx: _Context, max_rows: int) -> None:
        self._ctx = ctx
        self._max_rows = max_rows
        tol = float(np.max(ctx.rtol)) if float(np.max(ctx.rtol)) > 0.0 else float(np.max(ctx.atol))
        guess = int(-math.log10(tol + 1e-40) * 0.6 + 1.5)
        self._k = max(min(3, max_rows), min(max_rows - 1, guess))
        # Evaluations up to row j: f0 once, then 2 j per row.
        work = [0.0, 1.0]
        for j in range(1, max_rows + 1):
            work.append(work[-1] + 2 * j)
        self._work = work[1:]

    def _bad(self) -> _Trial:
        return _Trial(None, None, False, None, 1.0, _no_segment)

    def _norm(self, y: Any, y_new: Any, err_vec: Any) -> float:
        ctx = self._ctx
        out = StepOutput(y_new, None, [], err_vec, None)
        return ctx.error_norm(*_error_inputs(y, out, ctx.rtol, ctx.atol, ctx.deriv))

    @staticmethod
    def _optimal(h_abs: float, err: float, j: int) -> float:
        if err == 0.0:
            return h_abs * _FAC_MAX
        fac = _SAFETY_1 * float((_SAFETY_2 / err) ** (1.0 / (2 * j - 1)))
        return h_abs * min(_FAC_MAX, max(_FAC_MIN, fac))

    def _select(self, steps: dict[int, float], j: int, accepted: bool) -> float:
        """Choose the next target row and return its step."""
        work = {i: self._work[i] / steps[i] for i in steps}
        k_new = j
        if j - 1 in work and work[j - 1] < _DECREASE * work[j]:
            k_new = j - 1
        elif (
            accepted
            and j + 1 <= self._max_rows
            and (j - 1 not in work or work[j] < _INCREASE * work[j - 1])
        ):
            k_new = j + 1
        self._k = max(2, min(self._max_rows, k_new))
        if k_new in steps:
            return steps[k_new]
        return steps[j] * self._work[k_new] / self._work[j]

    def trial(self, t: float, y: Any, h: float, f0: Any) -> _Trial:
        ctx = self._ctx
        f = ctx.f
        deriv = ctx.deriv
        h_abs = abs(h)

        def finite(x: Any) -> bool:
            return _all_finite(x, deriv)

        k = self._k
        lo = max(2, k - 1)
        hi = min(self._max_rows, k + 1)
        row: list[Any] = []
        mid_row: list[Any] = []
        steps: dict[int, float] = {}
        err = math.nan
        j = 0
        # Overflow or inf - inf inside a rejected step is handled by the finiteness checks.
        with np.errstate(over="ignore", invalid="ignore"):
            for j in range(1, hi + 1):
                y_end, y_mid, ok = midpoint_row(f, t, y, h, f0, 2 * j, ctx.need_dense, finite)
                if not ok:
                    return self._bad()
                row = extrapolate(row, y_end, j)
                if ctx.need_dense:
                    mid_row = extrapolate(mid_row, y_mid, j)
                if j < 2:
                    continue
                err = self._norm(y, row[-1], row[-1] - row[-2])
                if not math.isfinite(err):
                    return self._bad()
                steps[j] = self._optimal(h_abs, err, j)
                if j >= lo and err <= 1.0:
                    break
            exponent = 1.0 / (2 * j - 1)
            y_new = row[-1]
            if err > 1.0:
                proposal = min(self._select(steps, j, False), _REJECT * h_abs)
                return _Trial(y_new, None, True, err, exponent, _no_segment, proposal=proposal)
            proposal = self._select(steps, j, True)
            f_new = f(t + h, y_new)
            if not finite(f_new):
                return self._bad()
            if not ctx.need_dense:
                return _Trial(y_new, f_new, True, err, exponent, _no_segment, proposal=proposal)
            y_mid = mid_row[-1]
            f_mid = f(t + 0.5 * h, y_mid)
            if not finite(f_mid):
                return self._bad()
            quintic, diffs = self._interpolants(y, y_new, y_mid, h, f0, f_mid, f_new)
            err_dense = max(
                self._norm(y, y_new, _combine([x**m for m in range(1, 6)], diffs))
                for x in _CHECK_POINTS
            )
            if not math.isfinite(err_dense):
                return self._bad()
            dense_step = self._optimal(h_abs, err_dense, 3)
            proposal = min(proposal, dense_step)
            if err_dense > 1.0:
                return _Trial(
                    y_new,
                    None,
                    True,
                    err_dense,
                    _INTERPOLANT_EXPONENT,
                    _no_segment,
                    proposal=min(proposal, _REJECT * h_abs),
                )

        def segment(f_end: Any) -> Segment:
            return power_segment(t, h, y, quintic)

        return _Trial(y_new, f_new, True, err, exponent, segment, proposal=proposal)

    @staticmethod
    def _interpolants(
        y: Any, y_new: Any, y_mid: Any, h: float, f0: Any, f_mid: Any, f_new: Any
    ) -> tuple[list[Any], list[Any]]:
        """Power coefficients of the quintic, and quintic minus quartic."""
        d_mid = y_mid - y
        d_new = y_new - y
        rhs5 = [h * f0, d_mid, h * f_mid, d_new, h * f_new]
        rhs4 = [h * f0, d_mid, d_new, h * f_new]
        c5 = [_combine(_INV5[m], rhs5) for m in range(5)]
        c4 = [_combine(_INV4[m], rhs4) for m in range(4)]
        diffs = [c5[m] - c4[m] for m in range(4)] + [c5[4]]
        return c5, diffs

    def accept(self, t_new: float, trial: _Trial, f_new: Any) -> float | None:
        return None

    def restart(self) -> None:
        return None


class GraggBulirschStoer(_Adaptive):
    """Gragg-Bulirsch-Stoer adaptive extrapolation method.

    Same interface as :class:`DormandPrince853`, with ``max_rows`` in place of a fixed order.
    The order of a step is chosen by how many rows of the extrapolation table it needs, up
    to order ``2 * max_rows``. It suits smooth problems at tight tolerances.

    With dense output or events, a step is also limited by the accuracy of its interpolant,
    so it is shorter than the step of a run without them. The accuracy of a run with a
    ``Gradient`` state is the same as that of a plain run.

    Args:
        rtol: Relative tolerance, a scalar or one value per state component.
        atol: Absolute tolerance, a scalar or one value per state component.
        max_rows: Largest number of rows of the extrapolation table, from 2 to 12.
        first_step: Initial step size, or ``None`` to choose one automatically.
        min_step: Smallest allowed step. Below it, :class:`StepSizeError` is raised.
        max_step: Largest allowed step.
        max_evaluations: Budget of right-hand-side evaluations.
        derivative_error_control: If true, derivative components also enter the error norm
            and the non-finite checks. By default only values do.

    Raises:
        ValueError: If ``max_rows`` is outside 2 to 12, or for invalid tolerances or steps.

    Example:
        >>> import numpy as np
        >>> from laskin.ode import GraggBulirschStoer
        >>> res = GraggBulirschStoer(rtol=1e-10, atol=1e-12).solve(
        ...     lambda t, y: -y, (0.0, 1.0), np.array([1.0])
        ... )
        >>> bool(abs(res.y[0] - np.exp(-1.0)) < 1e-9)
        True

    Reference:
        Hairer, Norsett and Wanner, Solving Ordinary Differential Equations I, 2nd ed.,
        section II.9.
    """

    def __init__(
        self,
        rtol: float | ArrayLike = 1e-10,
        atol: float | ArrayLike = 1e-10,
        *,
        max_rows: int = 8,
        first_step: float | None = None,
        min_step: float = 0.0,
        max_step: float = np.inf,
        max_evaluations: int = 10_000_000,
        derivative_error_control: bool = False,
    ) -> None:
        if not 2 <= max_rows <= _MAX_ROWS_LIMIT:
            raise ValueError(f"max_rows must be between 2 and {_MAX_ROWS_LIMIT}, got {max_rows}")
        super().__init__(
            rtol,
            atol,
            first_step=first_step,
            min_step=min_step,
            max_step=max_step,
            max_evaluations=max_evaluations,
            derivative_error_control=derivative_error_control,
        )
        self.max_rows = max_rows

    @property
    def _start_order(self) -> int:
        # The first step is a guess; a step that is too large only costs a rejection.
        return 4

    def _make_stepper(self, ctx: _Context) -> _Stepper:
        return _GBSStepper(ctx, self.max_rows)
