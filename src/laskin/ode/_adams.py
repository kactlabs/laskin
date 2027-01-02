"""Adams-Bashforth and Adams-Moulton multistep methods.

Both keep the derivatives of the last accepted points. A step of size ``h`` needs them on a
grid with spacing ``h``. If the step size differs from the spacing of the stored points, the
derivatives are re-sampled by Lagrange interpolation through the nearest stored points. This
is the interpolation approach to variable steps in Hairer, Norsett and Wanner, "Solving
Ordinary Differential Equations I", 2nd ed., section III.5 (an alternative to variable
coefficients), with the error of the re-sampling of higher order than the method.

* Adams-Bashforth of order ``p`` advances with the explicit formula on ``p`` points and
  estimates the error from the formula of order ``p + 1``.
* Adams-Moulton of order ``p`` is a predictor-corrector pair (PECE): the Bashforth formula of
  order ``p`` predicts, and the Moulton formula of order ``p`` corrects. The error is
  estimated by Milne's device, ``C_M / (C_B - C_M)`` times the difference of the two, from the
  error constants of the formulas (same book, section III.2).

The first points after the start or after an event restart come from Dormand-Prince 8(5,3)
steps with its own error control. A step that needs more history than is stored is also taken
that way.

Dense output is the integral of the polynomial that the formula integrates (the Bashforth
polynomial, or for the predictor-corrector pair the corrector polynomial through the predicted
derivative), so at the end of the step it reproduces the step up to rounding. A linear term
removes that rounding difference, so the interpolant ends exactly at the new state.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any, Final, Literal

import numpy as np
from numpy.typing import ArrayLike

from laskin.ode._interpolants import Segment, power_segment
from laskin.ode._kernels import StepOutput, _combine, lagrange_weights
from laskin.ode._solver import (
    _Adaptive,
    _all_finite,
    _Context,
    _error_inputs,
    _RKStepper,
    _Stepper,
    _Trial,
)
from laskin.ode._tableaux import (
    ADAMS_MAX_ORDER,
    DORMAND_PRINCE_853,
    adams_bashforth_weights,
    adams_dense_weights,
    adams_error_constant,
    adams_moulton_weights,
)

__all__ = ["AdamsBashforth", "AdamsMoulton"]

# Growth limit of the step, and the growth below which the step is kept. Keeping the step
# avoids re-sampling the history at every step.
_GROWTH: Final = 2.0
_HOLD: Final = 1.2
# Distance, in steps, under which a stored point counts as being on the grid.
_ON_GRID: Final = 1e-13
# A step shorter than this fraction of the last spacing of the history rebuilds the history.
_SHRINK: Final = 1.0 - 1e-9
_STARTER_EXPONENT: Final = 1.0 / 8.0


def _no_segment(f_new: Any) -> Segment:
    raise AssertionError("a rejected step has no dense segment")


class _AdamsStepper:
    """Adams step with history in the derivative values at past accepted points."""

    def __init__(self, ctx: _Context, order: int, corrector: bool) -> None:
        self._ctx = ctx
        self._p = order
        self._corrector = corrector
        # Derivatives needed for one step: p for the Moulton pair, p + 1 for Bashforth.
        self._need = order if corrector else order + 1
        self._hist: deque[tuple[float, Any]] = deque(maxlen=2 * self._need + 2)
        self._starter = _RKStepper(ctx, DORMAND_PRINCE_853, "dp853", False, _STARTER_EXPONENT)
        c_b = adams_error_constant("bashforth", order)
        c_m = adams_error_constant("moulton", order)
        self._milne = float(c_m / (c_m - c_b))

    # -- history ----------------------------------------------------------------------------

    def _grid_values(self, t: float, h: float) -> list[Any] | None:
        """Derivatives at ``t, t - h, ..., t - (need - 1) h``, or ``None`` if not enough."""
        need = self._need
        hist = list(self._hist)
        u = [(ti - t) / h for ti, _ in hist]
        if u[0] > -(need - 1) + 1e-9:
            return None
        out: list[Any] = []
        for j in range(need):
            target = float(-j)
            order = sorted(range(len(u)), key=lambda i: abs(u[i] - target))
            if abs(u[order[0]] - target) <= _ON_GRID:
                out.append(hist[order[0]][1])
                continue
            pick = order[: need + 2]
            weights = lagrange_weights([u[i] for i in pick], target)
            out.append(_combine(weights, [hist[i][1] for i in pick]))
        return out

    def accept(self, t_new: float, trial: _Trial, f_new: Any) -> float | None:
        self._hist.append((t_new, f_new))
        if len(self._hist) < self._need or self._need < 2:
            return None
        span = abs(t_new - self._hist[0][0])
        return span / (self._need - 1)

    def restart(self) -> None:
        self._hist.clear()

    # -- steps ------------------------------------------------------------------------------

    def _bad(self) -> _Trial:
        return _Trial(None, None, False, None, 1.0, _no_segment)

    def trial(self, t: float, y: Any, h: float, f0: Any) -> _Trial:
        hist = self._hist
        if not hist or hist[-1][0] != t:
            hist.clear()
            hist.append((t, f0))
        if len(hist) >= 2 and abs(h) < abs(hist[-1][0] - hist[-2][0]) * _SHRINK:
            # Derivatives re-sampled from a coarser grid would carry an interpolation error
            # the error estimate does not see, so the history is rebuilt at the new step.
            last = hist[-1]
            hist.clear()
            hist.append(last)
        fh = self._grid_values(t, h)
        if fh is None:
            start = self._starter.trial(t, y, h, f0)
            # The starting steps keep their size, so that the Adams steps that follow have
            # history on their own grid.
            start.max_factor = 1.0
            start.hold = math.inf
            return start
        ctx = self._ctx
        f = ctx.f
        p = self._p
        with np.errstate(over="ignore", invalid="ignore"):
            y_low = y + h * _combine(adams_bashforth_weights(p), fh[:p])
            f_pred = None
            if self._corrector:
                f_pred = f(t + h, y_low)
                if not (_all_finite(y_low, ctx.deriv) and _all_finite(f_pred, ctx.deriv)):
                    return self._bad()
                y_new = y + h * _combine(adams_moulton_weights(p), [f_pred, *fh[: p - 1]])
                err_vec = self._milne * (y_new - y_low)
            else:
                y_new = y_low
                y_high = y + h * _combine(adams_bashforth_weights(p + 1), fh[: p + 1])
                err_vec = y_high - y_new
            f_new = f(t + h, y_new)
            out = StepOutput(y_new, f_new, [], err_vec, None)
            if not all(_all_finite(a, ctx.deriv) for a in (y_new, f_new, err_vec)):
                return self._bad()
            err = ctx.error_norm(*_error_inputs(y, out, ctx.rtol, ctx.atol, ctx.deriv))
        # The interpolant is the integral of the polynomial the formula integrates, so it uses
        # the same derivatives as the step (for Bashforth, none at the new point).
        kind: Literal["bashforth", "moulton"] = "moulton" if self._corrector else "bashforth"
        nodes = [f_pred, *fh[: p - 1]] if self._corrector else fh[:p]

        def segment(f_end: Any) -> Segment:
            weights = adams_dense_weights(kind, p)
            coefficients = [h * _combine(w, nodes) for w in weights]
            total = coefficients[0]
            for c in coefficients[1:]:
                total = total + c
            # Make the polynomial end exactly at the new state.
            coefficients[0] = coefficients[0] + ((y_new - y) - total)
            return power_segment(t, h, y, coefficients)

        return _Trial(y_new, f_new, True, err, 1.0 / (p + 1), segment, _GROWTH, hold=_HOLD)


class _AdamsBase(_Adaptive):
    """Constructor shared by the two Adams methods."""

    _corrector: bool

    def __init__(
        self,
        rtol: float | ArrayLike,
        atol: float | ArrayLike,
        order: int,
        *,
        first_step: float | None,
        min_step: float,
        max_step: float,
        max_evaluations: int,
        derivative_error_control: bool,
    ) -> None:
        if isinstance(order, bool) or not isinstance(order, int | np.integer):
            raise ValueError(f"order must be an integer, got {order!r}")
        if not 1 <= order <= ADAMS_MAX_ORDER:
            raise ValueError(f"order must be between 1 and {ADAMS_MAX_ORDER}, got {order}")
        super().__init__(
            rtol,
            atol,
            first_step=first_step,
            min_step=min_step,
            max_step=max_step,
            max_evaluations=max_evaluations,
            derivative_error_control=derivative_error_control,
        )
        self.order = int(order)

    @property
    def _start_order(self) -> int:
        return self.order

    def _make_stepper(self, ctx: _Context) -> _Stepper:
        return _AdamsStepper(ctx, self.order, self._corrector)


class AdamsBashforth(_AdamsBase):
    """Adams-Bashforth explicit multistep method of a chosen order.

    Same interface as :class:`DormandPrince853`. The step size is controlled from the
    difference to the formula of the next higher order. A run starts, and restarts after an
    event that resets the run, with Dormand-Prince 8(5,3) steps. It suits smooth, non-stiff
    problems with costly right-hand sides, since it needs one evaluation per step.

    Args:
        rtol: Relative tolerance, a scalar or one value per state component.
        atol: Absolute tolerance, a scalar or one value per state component.
        order: Order of the formula, from 1 to 12.
        first_step: Initial step size, or ``None`` to choose one automatically.
        min_step: Smallest allowed step. Below it, :class:`StepSizeError` is raised.
        max_step: Largest allowed step.
        max_evaluations: Budget of right-hand-side evaluations.
        derivative_error_control: If true, derivative components also enter the error norm
            and the non-finite checks. By default only values do.

    Raises:
        ValueError: If ``order`` is outside 1 to 12, or for invalid tolerances or steps.

    Example:
        >>> import numpy as np
        >>> from laskin.ode import AdamsBashforth
        >>> res = AdamsBashforth(rtol=1e-10, atol=1e-12, order=8).solve(
        ...     lambda t, y: -y, (0.0, 1.0), np.array([1.0])
        ... )
        >>> bool(abs(res.y[0] - np.exp(-1.0)) < 1e-8)
        True

    Reference:
        Hairer, Norsett and Wanner, Solving Ordinary Differential Equations I, 2nd ed.,
        section III.1.
    """

    _corrector = False

    def __init__(
        self,
        rtol: float | ArrayLike = 1e-10,
        atol: float | ArrayLike = 1e-10,
        *,
        order: int = 6,
        first_step: float | None = None,
        min_step: float = 0.0,
        max_step: float = np.inf,
        max_evaluations: int = 10_000_000,
        derivative_error_control: bool = False,
    ) -> None:
        super().__init__(
            rtol,
            atol,
            order,
            first_step=first_step,
            min_step=min_step,
            max_step=max_step,
            max_evaluations=max_evaluations,
            derivative_error_control=derivative_error_control,
        )


class AdamsMoulton(_AdamsBase):
    """Adams-Bashforth-Moulton predictor-corrector method of a chosen order.

    Same interface as :class:`DormandPrince853`. Each step predicts with the Bashforth
    formula, evaluates the right-hand side, corrects with the Moulton formula and evaluates
    again, so it takes two evaluations per step. The error is estimated from the difference
    of predictor and corrector. A run starts, and restarts after an event that resets the run,
    with Dormand-Prince 8(5,3) steps.

    Args:
        rtol: Relative tolerance, a scalar or one value per state component.
        atol: Absolute tolerance, a scalar or one value per state component.
        order: Order of both formulas, from 1 to 12.
        first_step: Initial step size, or ``None`` to choose one automatically.
        min_step: Smallest allowed step. Below it, :class:`StepSizeError` is raised.
        max_step: Largest allowed step.
        max_evaluations: Budget of right-hand-side evaluations.
        derivative_error_control: If true, derivative components also enter the error norm
            and the non-finite checks. By default only values do.

    Raises:
        ValueError: If ``order`` is outside 1 to 12, or for invalid tolerances or steps.

    Example:
        >>> import numpy as np
        >>> from laskin.ode import AdamsMoulton
        >>> res = AdamsMoulton(rtol=1e-10, atol=1e-12, order=8).solve(
        ...     lambda t, y: -y, (0.0, 1.0), np.array([1.0])
        ... )
        >>> bool(abs(res.y[0] - np.exp(-1.0)) < 1e-8)
        True

    Reference:
        Hairer, Norsett and Wanner, Solving Ordinary Differential Equations I, 2nd ed.,
        sections III.1 and III.2.
    """

    _corrector = True

    def __init__(
        self,
        rtol: float | ArrayLike = 1e-10,
        atol: float | ArrayLike = 1e-10,
        *,
        order: int = 6,
        first_step: float | None = None,
        min_step: float = 0.0,
        max_step: float = np.inf,
        max_evaluations: int = 10_000_000,
        derivative_error_control: bool = False,
    ) -> None:
        super().__init__(
            rtol,
            atol,
            order,
            first_step=first_step,
            min_step=min_step,
            max_step=max_step,
            max_evaluations=max_evaluations,
            derivative_error_control=derivative_error_control,
        )
