"""Step-size control and the public explicit Runge-Kutta solvers.

The step kernel lives in :mod:`laskin.ode._kernels` and the coefficients in
:mod:`laskin.ode._tableaux`. This module adds the error norm, the step-size controller, step
limits, non-finite handling and the immutable :class:`ODEResult`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any, Final, Literal, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from laskin.diff import Gradient, Hessian
from laskin.errors import ConvergenceError, DimensionError, StepSizeError
from laskin.ode._events import Action, Crossing, Event, EventDetector, EventRecord, _scalar
from laskin.ode._interpolants import (
    DenseKind,
    DenseSolution,
    Segment,
    constant_segment,
    step_segment,
)
from laskin.ode._kernels import StepOutput, rk_step
from laskin.ode._tableaux import (
    DORMAND_PRINCE_54,
    DORMAND_PRINCE_853,
    RUNGE_KUTTA_4,
    Tableau,
)

__all__ = ["DormandPrince54", "DormandPrince853", "ODEResult", "RungeKutta4"]

Vec = NDArray[np.float64]
State = Vec | Gradient | Hessian
Rhs = Callable[[float, Any], Any]

_SAFETY: Final = 0.9
_MIN_FACTOR: Final = 0.2
_MAX_FACTOR: Final = 10.0
_SPACING_FACTOR: Final = 10.0
# A step within this relative slack of the end time is taken as the final step, so that
# rounding in ``t + h`` does not leave a sliver of the interval for an extra step.
_FINAL_SLACK: Final = 1.0 + 1e-12
# The slope of an event function is zero to working precision when, over the step that holds
# the event, it is below this fraction of the mean rate needed to change ``g`` by its size at
# the ends of the step. A zero of ``g`` with zero slope (an odd-order touch) can only be
# located to about the square root of the rounding unit, so the slope there is this small.
_SLOPE_EPS: Final = math.sqrt(float(np.finfo(np.float64).eps))
# Weight of the order-3 estimate in the combined DOP853 error norm (Hairer, Norsett and
# Wanner, "Solving ODEs I", section II.5, and dop853.f).
_DP8_E3_WEIGHT: Final = 0.01


@dataclass(frozen=True, slots=True)
class ODEResult:
    """Immutable result of an ODE integration.

    Attributes:
        t: Final time.
        y: Final state, as a read-only array, or a ``Gradient`` or ``Hessian`` with read-only
            arrays when the initial state was one. Its derivatives are the derivatives of the
            final state with respect to the seeded variables (initial state and parameters).
        status: ``"finished"`` or ``"stopped_by_event"``.
        events: Event records, in the order they occurred.
        sol: Dense solution over the whole span, or ``None`` when dense output was not
            requested.
        n_steps: Number of accepted steps.
        n_rejected: Number of rejected steps.
        n_evaluations: Number of right-hand-side evaluations.
        t_derivative: For a run stopped by an event with a ``Gradient`` state, the
            derivatives of the final time ``t`` with respect to the seeded variables, shape
            ``(n,)``. ``None`` otherwise.
    """

    t: float
    y: State
    status: Literal["finished", "stopped_by_event"]
    events: tuple[EventRecord, ...]
    sol: DenseSolution | None
    n_steps: int
    n_rejected: int
    n_evaluations: int
    t_derivative: Vec | None = None


def _frozen(a: Any) -> Vec:
    out = np.array(a, dtype=np.float64, copy=True)
    out.flags.writeable = False
    return out


def _readonly(x: State) -> State:
    """Copy of ``x`` whose arrays are read-only."""
    if isinstance(x, Hessian):
        return Hessian(_frozen(x.value), _frozen(x.deriv), _frozen(x.second))
    if isinstance(x, Gradient):
        return Gradient(_frozen(x.value), _frozen(x.deriv))
    return _frozen(x)


def _val(x: Any) -> Vec:
    """Values of a plain array or derivative type."""
    return np.asarray(x.value if isinstance(x, Gradient | Hessian) else x, dtype=np.float64)


def _comps(x: Any, ref: Sequence[Vec]) -> list[Vec]:
    """Value and derivative arrays of ``x``, laid out like ``ref`` (zeros for a constant)."""
    if isinstance(x, Hessian):
        parts = [x.value, x.deriv, x.second]
    elif isinstance(x, Gradient):
        parts = [x.value, x.deriv]
    else:
        parts = [np.asarray(x, dtype=np.float64)]
    if len(parts) != len(ref):
        if len(parts) == 1:
            return [parts[0], *(np.zeros_like(r) for r in ref[1:])]
        raise TypeError("derivative order of the right-hand side differs from the state")
    return parts


def _all_finite(x: Any, with_derivatives: bool) -> bool:
    if not with_derivatives:
        return bool(np.all(np.isfinite(_val(x))))
    if isinstance(x, Hessian):
        return all(bool(np.all(np.isfinite(a))) for a in (x.value, x.deriv, x.second))
    if isinstance(x, Gradient):
        return all(bool(np.all(np.isfinite(a))) for a in (x.value, x.deriv))
    return bool(np.all(np.isfinite(x)))


def _expand(tol: Vec, like: Vec) -> Vec:
    """Broadcast a per-component tolerance over trailing derivative axes."""
    return tol.reshape(tol.shape + (1,) * (like.ndim - tol.ndim))


def _rms(x: Vec) -> float:
    return float(np.sqrt(np.mean(x * x)))


def _check_tolerance(name: str, value: ArrayLike) -> Vec:
    arr = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError(f"{name} must be finite and non-negative")
    return arr


def _tolerance_for(name: str, arr: Vec, shape: tuple[int, ...]) -> Vec:
    if arr.ndim == 0:
        return np.full(shape, float(arr))
    if arr.shape != shape:
        raise ValueError(f"{name} has shape {arr.shape}, expected a scalar or shape {shape}")
    return arr


@dataclass(slots=True)
class _Trial:
    """One attempted step, as returned by a stepper.

    Attributes:
        y_new: State at the end of the step.
        f_new: Derivative at the end of the step, or ``None`` if it was not computed.
        finite: False if a value needed for the step was not finite (the step is halved).
        err: Error norm (1 is the tolerance), or ``None`` for a fixed-step method.
        exponent: The error behaves like ``h ** (1 / exponent)``; it sets the step update.
        segment: Builds the dense segment of the step from the derivative at its end.
        max_factor: Largest growth of the step after this one.
        hold: After an acceptance, a step factor below this keeps the step as it is.
        proposal: Size of the next step (after an acceptance) or of the retry (after a
            rejection), when the stepper chooses it itself. ``None`` uses the standard
            controller with ``exponent``.
    """

    y_new: Any
    f_new: Any
    finite: bool
    err: float | None
    exponent: float
    segment: Callable[[Any], Segment]
    max_factor: float = _MAX_FACTOR
    hold: float = 0.0
    proposal: float | None = None


@dataclass(frozen=True, slots=True)
class _Context:
    """What a stepper needs from the run: the wrapped right-hand side and the tolerances."""

    f: Callable[[float, Any], Any]
    shape: tuple[int, ...]
    rtol: Vec
    atol: Vec
    deriv: bool
    need_dense: bool
    error_norm: Callable[[Vec, Vec | None, Vec], float]


class _Stepper(Protocol):
    """Advances the state by one attempted step. One instance serves one run."""

    def trial(self, t: float, y: Any, h: float, f0: Any) -> _Trial: ...

    def accept(self, t_new: float, trial: _Trial, f_new: Any) -> float | None:
        """Record an accepted step. Returns a bound on the next step, or ``None``."""
        ...

    def restart(self) -> None:
        """Forget the history after an event restarts the run."""
        ...


class _RKStepper:
    """One explicit Runge-Kutta step, with its embedded error estimate."""

    def __init__(
        self, ctx: _Context, tab: Tableau, kind: DenseKind, fixed: bool, exponent: float
    ) -> None:
        self._ctx = ctx
        self._arrays = tab.arrays()
        self._kind = kind
        self._fixed = fixed
        self._exponent = exponent

    def trial(self, t: float, y: Any, h: float, f0: Any) -> _Trial:
        ctx = self._ctx
        f = ctx.f
        # Overflow or inf - inf inside a rejected step is handled by the finiteness check.
        with np.errstate(over="ignore", invalid="ignore"):
            out = rk_step(f, t, y, h, f0, *self._arrays)
        finite = all(
            _all_finite(a, ctx.deriv)
            for a in (out.y_new, out.f_new, out.err, out.err3)
            if a is not None
        )
        err: float | None = None
        if finite and not self._fixed:
            assert out.err is not None
            err = ctx.error_norm(*_error_inputs(y, out, ctx.rtol, ctx.atol, ctx.deriv))

        def segment(f_new: Any) -> Segment:
            return step_segment(self._kind, f, t, h, y, out.y_new, out.k, f_new)

        return _Trial(out.y_new, out.f_new, finite, err, self._exponent, segment)

    def accept(self, t_new: float, trial: _Trial, f_new: Any) -> float | None:
        return None

    def restart(self) -> None:
        return None


class _ExplicitRK:
    """Common machinery for the explicit Runge-Kutta solvers."""

    _tableau: Tableau
    _error_exponent: float
    _dense_kind: DenseKind

    def __init__(
        self,
        rtol: float | ArrayLike,
        atol: float | ArrayLike,
        *,
        first_step: float | None,
        min_step: float,
        max_step: float,
        max_evaluations: int,
        derivative_error_control: bool = False,
    ) -> None:
        self._rtol = _check_tolerance("rtol", rtol)
        self._atol = _check_tolerance("atol", atol)
        if np.any(self._rtol + self._atol <= 0.0):
            raise ValueError("rtol + atol must be positive for every component")
        if first_step is not None and not (first_step > 0.0 and math.isfinite(first_step)):
            raise ValueError("first_step must be positive and finite")
        if not min_step >= 0.0 or not math.isfinite(min_step):
            raise ValueError("min_step must be non-negative and finite")
        if not max_step > 0.0:
            raise ValueError("max_step must be positive")
        if min_step > max_step:
            raise ValueError("min_step must not exceed max_step")
        _check_evaluations(max_evaluations)
        self.first_step = first_step
        self.min_step = min_step
        self.max_step = max_step
        self.max_evaluations = max_evaluations
        self.derivative_error_control = derivative_error_control

    # -- public -----------------------------------------------------------------------------

    def solve(
        self,
        rhs: Rhs,
        t_span: tuple[float, float],
        y0: State,
        *,
        events: Sequence[Event] = (),
        dense: bool = False,
    ) -> ODEResult:
        """Integrate ``y' = rhs(t, y)`` from ``t_span[0]`` to ``t_span[1]``.

        Integration runs backward when ``t_span[1] < t_span[0]``.
        ``Action.STOP`` ends the run at the event (status ``"stopped_by_event"``).
        ``Action.RESET_STATE`` and ``Action.RESET_DERIVATIVES`` cut the step at the event,
        discard the rest of it and restart from the event with a fresh ``rhs`` evaluation.
        Events simultaneous (within tolerance) with and registered after such an event are
        not processed, as the rest of the step is discarded.
        With a ``Gradient`` state the event time is located from values only. Its derivative
        ``dt*`` is then taken from the event function, ``g`` and ``rhs`` must accept a
        ``Gradient`` time as well as a ``Gradient`` state (use NumPy ufuncs on ``t``), and
        the derivatives of the state include the change of the event time (see the design
        notes on events and derivatives). Event records then hold ``Gradient`` states at the
        moving event time and ``t_derivative``. The derivatives of a dense solution are at
        fixed time, so they differ from those of a stopped run's final state by ``f dt*``.
        ``y0`` may be a ``Gradient`` or ``Hessian`` (from ``variables``, including any
        parameters), and ``rhs`` then receives and returns that type. The result carries the
        derivatives of the final state. The step size is controlled from values only unless
        ``derivative_error_control`` is true, so the values match a plain run exactly.

        Args:
            rhs: Function ``rhs(t, y)`` returning ``dy/dt`` with the shape of ``y``, in
                state units per second.
            t_span: ``(t0, t1)`` in seconds.
            y0: Initial state of shape ``(n,)`` in SI units (angles in radians). A plain
                array, ``Gradient`` or ``Hessian``.
            events: Event functions to watch, each an :class:`Event`.
            dense: If true, the result carries a dense solution ``sol`` valid on the span.

        Returns:
            An :class:`ODEResult` with the final time ``t`` (s), final state ``y`` of shape
            ``(n,)``, ``sol`` (or ``None``), the event records and ``status``.

        Example:
            >>> import numpy as np
            >>> from laskin.ode import DormandPrince853
            >>> res = DormandPrince853(rtol=1e-10, atol=1e-12).solve(
            ...     lambda t, y: -y, (0.0, 1.0), np.array([1.0])
            ... )
            >>> bool(abs(res.y[0] - np.exp(-1.0)) < 1e-9)
            True

        Reference:
            Hairer, Norsett and Wanner, Solving Ordinary Differential Equations I, 2nd ed.,
            sections II.2 and II.5. Event location follows Hipparchus ``EventHandler``.

        Raises:
            TypeError: If ``y0`` is a plain array but ``rhs`` returns a derivative type.
            NotImplementedError: If ``events`` is used with a ``Hessian`` state. Raised
                before the first step.
            ConvergenceError: If, with a ``Gradient`` state, the time derivative of an event
                function is zero to working precision at a located event.
            TypeError: If ``events`` holds something other than :class:`Event`.
            StepSizeError: If the step falls below ``min_step`` or ten times the float spacing
                at ``t``. Carries the last valid time and state.
            ConvergenceError: If ``max_evaluations`` is exhausted.
            ValueError: For invalid input or a non-finite initial derivative.
        """
        _reject_deferred(events, y0)
        t0, t1 = float(t_span[0]), float(t_span[1])
        y: State = _readonly(y0 if isinstance(y0, Gradient | Hessian) else np.asarray(y0, float))
        shape = _val(y).shape
        if len(shape) != 1 or _val(y).size == 0:
            raise ValueError(f"y0 must be a non-empty 1-D array, received shape {shape}")
        if not (math.isfinite(t0) and math.isfinite(t1)):
            raise ValueError("t_span must be finite")
        return self._integrate(rhs, t0, t1, y, dense, events)

    # -- hooks ------------------------------------------------------------------------------

    @property
    def _fixed_step(self) -> float | None:
        return None

    @property
    def _start_order(self) -> int:
        """Order used by the automatic choice of the first step."""
        return self._tableau.error_order

    def _make_stepper(self, ctx: _Context) -> _Stepper:
        return _RKStepper(
            ctx,
            self._tableau,
            self._dense_kind,
            self._fixed_step is not None,
            self._error_exponent,
        )

    def _error_norm(self, out_err: Vec, out_err3: Vec | None, scale: Vec) -> float:
        """Error norm of flat arrays (the components are already concatenated)."""
        q = out_err / scale
        if out_err3 is None:
            return _rms(q)
        # Combined DOP853 norm: |h| * e5^2 / sqrt(n * (e5^2 + 0.01 * e3^2)), where the
        # errors here already include h, so h cancels.
        a = float(np.sum(q * q))
        b = float(np.sum((out_err3 / scale) ** 2))
        denom = a + _DP8_E3_WEIGHT * b
        if denom <= 0.0:
            return 0.0
        return a / math.sqrt(q.size * denom)

    # -- integration ------------------------------------------------------------------------

    def _integrate(
        self,
        rhs: Rhs,
        t0: float,
        t1: float,
        y_start: State,
        dense: bool = False,
        events: Sequence[Event] = (),
    ) -> ODEResult:
        shape = _val(y_start).shape
        deriv = self.derivative_error_control
        fixed = self._fixed_step
        n_eval = 0

        plain = not isinstance(y_start, Gradient | Hessian)

        def f(t: float, y: Any) -> Any:
            nonlocal n_eval
            n_eval += 1
            out = rhs(t, y)
            if isinstance(out, Gradient | Hessian):
                if plain:
                    raise TypeError("rhs returned a derivative type but y0 is a plain array")
            else:
                out = np.asarray(out, dtype=np.float64)
            if _val(out).shape != shape:
                raise DimensionError(shape, _val(out).shape, context="rhs output")
            return out

        rtol = _tolerance_for("rtol", self._rtol, shape)
        atol = _tolerance_for("atol", self._atol, shape)

        t, y = t0, y_start
        if t0 == t1:
            sol = DenseSolution._from_segments([constant_segment(t, y)], 1.0) if dense else None
            return ODEResult(t, _readonly(y), "finished", (), sol, 0, 0, 0)
        direction = 1.0 if t1 > t0 else -1.0

        f_init = f(t, y)
        if not _all_finite(f_init, deriv):
            raise ValueError("rhs is not finite at the initial point")

        if fixed is not None:
            h_abs = fixed
        else:
            if self.first_step is not None:
                h_abs = self.first_step
            else:
                h_abs = self._initial_step(f, t, y, f_init, direction, abs(t1 - t0), rtol, atol)
            h_abs = min(h_abs, self.max_step)

        detector = EventDetector(events, t, _val(y)) if events else None
        stepper = self._make_stepper(
            _Context(f, shape, rtol, atol, deriv, dense or detector is not None, self._error_norm)
        )
        records: list[EventRecord] = []
        segments: list[Segment] = []
        stopped = False
        t_deriv: Vec | None = None
        f0: Vec | None = f_init
        n_steps = n_rejected = 0
        while t != t1:
            if n_eval >= self.max_evaluations:
                raise ConvergenceError(
                    f"max_evaluations={self.max_evaluations} exhausted at t={t}",
                    best_estimate=(t, _readonly(y)),
                    iterations=n_steps,
                )
            remaining = t1 - t
            final = abs(remaining) <= h_abs * _FINAL_SLACK
            used = abs(remaining) if final else h_abs
            if not final and used < max(self.min_step, _SPACING_FACTOR * np.spacing(abs(t))):
                raise StepSizeError(
                    f"step size {used:.3e} at t={t} is below the allowed minimum",
                    time=t,
                    state=_readonly(y),
                )
            h = direction * used
            t_new = t1 if final else t + h
            if f0 is None:
                f0 = f(t, y)
            trial = stepper.trial(t, y, h, f0)
            if not trial.finite:
                n_rejected += 1
                h_abs = used / 2.0
                continue

            if fixed is None:
                err = trial.err
                assert err is not None
                if not math.isfinite(err):
                    n_rejected += 1
                    h_abs = used / 2.0
                    continue
                if err > 1.0:
                    n_rejected += 1
                    if trial.proposal is not None:
                        h_abs = trial.proposal
                    else:
                        h_abs = used * max(_MIN_FACTOR, _SAFETY * err**-trial.exponent)
                    continue
                factor = (
                    trial.max_factor
                    if err == 0.0
                    else min(trial.max_factor, _SAFETY * err**-trial.exponent)
                )
                if factor < trial.hold:
                    factor = 1.0
                proposed = used * factor if trial.proposal is None else trial.proposal
                h_abs = min(proposed, self.max_step)
            else:
                h_abs = fixed

            f_new = trial.f_new
            cut: _Cut | None = None
            if dense or detector is not None:
                if f_new is None:
                    f_new = f(t_new, trial.y_new)
                segment = trial.segment(f_new)
                if detector is not None:
                    found, cut = _step_events(detector, segment, t, t_new, y, trial.y_new, shape, f)
                    records.extend(found)
                    if cut is not None:
                        segment = _shorten(segment, cut.t)
                if dense and segment.t_lo < segment.t_hi:
                    segments.append(segment)
            limit = stepper.accept(t_new, trial, f_new)
            if limit is not None:
                h_abs = min(h_abs, limit)
            n_steps += 1
            if cut is None:
                t, y = t_new, trial.y_new
                f0 = f_new
                continue
            t, y = cut.t, _readonly(cut.y)
            if cut.stop:
                stopped = True
                t_deriv = cut.t_derivative
                break
            assert detector is not None
            detector.restart(t, _val(y), [cut.crossing])
            stepper.restart()
            f0 = None

        if dense and not segments:
            segments.append(constant_segment(t, y))
        sol = DenseSolution._from_segments(segments, direction) if dense else None
        status: Literal["finished", "stopped_by_event"] = (
            "stopped_by_event" if stopped else "finished"
        )
        return ODEResult(
            t, _readonly(y), status, tuple(records), sol, n_steps, n_rejected, n_eval, t_deriv
        )

    def _initial_step(
        self,
        f: Callable[[float, Any], Any],
        t: float,
        y: Any,
        f0: Any,
        direction: float,
        interval: float,
        rtol: Vec,
        atol: Vec,
    ) -> float:
        """Starting step from the size of the state and its derivative (Hairer et al.)."""
        f0_val = _val(f0)
        y_val = _val(y)
        scale = atol + np.abs(y_val) * rtol
        d0 = _rms(y_val / scale)
        d1 = _rms(f0_val / scale)
        h0 = 1e-6 if d0 < 1e-5 or d1 < 1e-5 else 0.01 * d0 / d1
        h0 = min(h0, interval)
        f1 = f(t + direction * h0, y + direction * h0 * f0)
        f1_val = _val(f1)
        if not np.all(np.isfinite(f1_val)):
            # No curvature estimate is available. The controller rejects the step if needed.
            return h0
        d2 = _rms((f1_val - f0_val) / scale) / h0
        if d1 <= 1e-15 and d2 <= 1e-15:
            h1 = max(1e-6, h0 * 1e-3)
        else:
            h1 = (0.01 / max(d1, d2)) ** (1.0 / (self._start_order + 1))
        return min(100.0 * h0, h1, interval)


def _error_inputs(
    y: Any, out: StepOutput, rtol: Vec, atol: Vec, with_derivatives: bool
) -> tuple[Vec, Vec | None, Vec]:
    """Flat error, order-3 error and scale, over values (and derivatives if requested)."""
    ref = _ref(y)
    y_old = _comps(y, ref)
    y_new = _comps(out.y_new, ref)
    err = _comps(out.err, ref)
    err3 = None if out.err3 is None else _comps(out.err3, ref)
    count = len(ref) if with_derivatives else 1
    scales = [
        _expand(atol, y_old[i])
        + _expand(rtol, y_old[i]) * np.maximum(np.abs(y_old[i]), np.abs(y_new[i]))
        for i in range(count)
    ]
    flat_scale = np.concatenate([s.ravel() for s in scales])
    flat_err = np.concatenate([e.ravel() for e in err[:count]])
    flat_err3 = None if err3 is None else np.concatenate([e.ravel() for e in err3[:count]])
    return flat_err, flat_err3, flat_scale


def _ref(x: Any) -> list[Vec]:
    if isinstance(x, Hessian):
        return [x.value, x.deriv, x.second]
    if isinstance(x, Gradient):
        return [x.value, x.deriv]
    return [np.asarray(x, dtype=np.float64)]


def _check_evaluations(max_evaluations: int) -> None:
    if max_evaluations < 1:
        raise ValueError("max_evaluations must be at least 1")


def _reject_deferred(events: Sequence[Event], y0: Any) -> None:
    for ev in events:
        if not isinstance(ev, Event):
            raise TypeError(f"events must be Event instances, received {type(ev).__name__}")
    if len(events) > 0 and isinstance(y0, Hessian):
        raise NotImplementedError(
            "events with Hessian states are not supported: second derivatives through events "
            "are out of scope"
        )


@dataclass(frozen=True, slots=True)
class _Cut:
    """A step cut by an event that stops or restarts the run.

    Attributes:
        t: Event time.
        y: State to continue from (the state after the action).
        stop: Whether the run ends here.
        crossing: The crossing, to be excluded from detection after the restart.
        t_derivative: Derivatives of ``t`` for a ``Gradient`` run, else ``None``.
    """

    t: float
    y: State
    stop: bool
    crossing: Crossing
    t_derivative: Vec | None = None


def _shorten(segment: Segment, t_event: float) -> Segment:
    """Same polynomial, valid only up to the event time."""
    if segment.h > 0.0:
        return replace(segment, t_hi=t_event)
    return replace(segment, t_lo=t_event)


def _apply_reset(event: Event, t: Any, y: Any, shape: tuple[int, ...]) -> State:
    """Apply ``event.reset``. ``t`` and ``y`` are plain, or a ``Gradient`` time and state."""
    assert event.reset is not None
    reset: Callable[[Any, Any], Any] = event.reset
    out = reset(t, y)
    value = np.asarray(out.value if isinstance(out, Gradient) else out, dtype=np.float64)
    if value.shape != shape:
        raise DimensionError(shape, value.shape, context="reset output")
    if not np.all(np.isfinite(value)):
        raise ValueError(f"reset of event {event.name!r} is not finite at t={float(_val(t))!r}")
    if not isinstance(y, Gradient):
        return _frozen(value)
    deriv = out.deriv if isinstance(out, Gradient) else np.zeros((*shape, y.n))
    return Gradient(_frozen(value), _frozen(deriv))


def _deriv_of(x: Any, n: int) -> Vec:
    """Derivatives of a scalar event function result (zeros for a constant), shape ``(n,)``."""
    if isinstance(x, Gradient):
        return np.asarray(np.broadcast_to(x.deriv, (n,)), dtype=np.float64)
    return np.zeros(n)


def _moving_state(
    event: Event,
    c: Crossing,
    solution: DenseSolution,
    f: Rhs,
    y_event: Vec,
    ends: Sequence[tuple[float, Vec]],
) -> tuple[Gradient, Vec]:
    """Steps 2 to 7 of "Events and derivatives": the event time derivative and moving state.

    Returns the state ``x- + f- dt*`` at the moving event time, and ``dt*`` (shape ``(n,)``).
    ``f-`` is taken at the end of the final bracket before the crossing, so that a change of
    dynamics at the event is seen on the correct side.

    Raises:
        ConvergenceError: If ``dg/dt`` is zero to working precision.
    """
    g: Callable[[Any, Any], Any] = event.function
    x_fixed = solution(c.t)
    assert isinstance(x_fixed, Gradient)
    x_minus = Gradient(y_event, x_fixed.deriv)
    n = x_minus.n
    numerator = _deriv_of(g(c.t, x_minus), n)
    x_before = solution(c.t_before)
    f_minus = _val(f(c.t_before, x_before))
    # dg/dt = Dg . f- + dg/dt, from one evaluation with a seed along the trajectory. The
    # same evaluation with a zero seed removes the direct dependence on the parameters.
    seeded = g(Gradient(c.t, np.ones(n)), Gradient(y_event, np.repeat(f_minus[:, None], n, axis=1)))
    direct = g(c.t, Gradient(y_event, np.zeros((*y_event.shape, n))))
    slope = float(_deriv_of(seeded, n)[0] - _deriv_of(direct, n)[0])
    scale = max(abs(_scalar(event.function(t, y))) for t, y in ends)
    width = abs(ends[1][0] - ends[0][0])
    if not math.isfinite(slope) or abs(slope) * width <= _SLOPE_EPS * scale:
        raise ConvergenceError(
            f"event {event.name!r} at t={c.t!r}: the time derivative of the event function "
            f"is zero to working precision ({slope!r}), so the event time has no derivative",
            best_estimate=(c.t, _frozen(y_event)),
            iterations=0,
        )
    dt = -numerator / slope
    shift = Gradient(0.0, dt)
    return x_minus + f_minus * shift, dt


def _step_events(
    detector: EventDetector,
    segment: Segment,
    t_a: float,
    t_b: float,
    y_a: Any,
    y_b: Any,
    shape: tuple[int, ...],
    f: Rhs,
) -> tuple[list[EventRecord], _Cut | None]:
    """Records of the events inside one accepted step, in the order they are handled.

    Handling stops at the first event that stops the run or resets the state. That event is
    returned as the cut; crossings after it are discarded. With a ``Gradient`` state the
    records and the cut carry derivatives through the event time (design, "Events and
    derivatives").
    """
    gradient = isinstance(y_a, Gradient)
    ya, yb = _val(y_a), _val(y_b)
    solution = DenseSolution._from_segments([segment], 1.0 if t_b >= t_a else -1.0)

    def state_at(t: float) -> Vec:
        if t == t_a:
            return ya
        if t == t_b:
            return yb
        return _frozen(_val(solution(t)))

    out: list[EventRecord] = []
    for c in detector.scan(t_a, t_b, state_at):
        ev = detector.events[c.index]
        y_event = state_at(c.t)
        before: Any = y_event
        t_arg: Any = c.t
        dt: Vec | None = None
        if gradient:
            before, dt = _moving_state(ev, c, solution, f, y_event, [(t_a, ya), (t_b, yb)])
            t_arg = Gradient(c.t, dt)
        if ev.action is Action.CONTINUE:
            out.append(EventRecord(ev, c.t, before, before, dt))
            continue
        if ev.action is Action.STOP:
            out.append(EventRecord(ev, c.t, before, before, dt))
            return out, _Cut(c.t, before, True, c, dt)
        after: Any = before
        if ev.action is Action.RESET_STATE:
            after = _apply_reset(ev, t_arg, before, shape)
        out.append(EventRecord(ev, c.t, before, after, dt))
        running: Any = after
        if dt is not None:
            # Back to fixed time, with the dynamics after the event.
            running = after - _val(f(c.t, after)) * Gradient(0.0, dt)
        return out, _Cut(c.t, running, False, c, dt)
    return out, None


class _Adaptive(_ExplicitRK):
    """Shared constructor of the adaptive Dormand-Prince methods.

    Args:
        rtol: Relative tolerance, a scalar or one value per state component.
        atol: Absolute tolerance, a scalar or one value per state component.
        first_step: Initial step size, or ``None`` to choose one automatically.
        min_step: Smallest allowed step. Below it, :class:`StepSizeError` is raised.
        max_step: Largest allowed step.
        max_evaluations: Budget of right-hand-side evaluations.
        derivative_error_control: If true, derivative components also enter the error norm
            and the non-finite checks. By default only values do.
    """

    def __init__(
        self,
        rtol: float | ArrayLike = 1e-10,
        atol: float | ArrayLike = 1e-10,
        *,
        first_step: float | None = None,
        min_step: float = 0.0,
        max_step: float = np.inf,
        max_evaluations: int = 10_000_000,
        derivative_error_control: bool = False,
    ) -> None:
        super().__init__(
            rtol,
            atol,
            first_step=first_step,
            min_step=min_step,
            max_step=max_step,
            max_evaluations=max_evaluations,
            derivative_error_control=derivative_error_control,
        )


class DormandPrince853(_Adaptive):
    """Dormand-Prince 8(5,3) adaptive method, the default for high-accuracy propagation."""

    _tableau = DORMAND_PRINCE_853
    _dense_kind = "dp853"
    _error_exponent = 1.0 / 8.0


class DormandPrince54(_Adaptive):
    """Dormand-Prince 5(4) adaptive method. Same interface as :class:`DormandPrince853`."""

    _tableau = DORMAND_PRINCE_54
    _dense_kind = "dp54"
    _error_exponent = 1.0 / 5.0


class RungeKutta4(_ExplicitRK):
    """Classical fixed-step Runge-Kutta method of order 4.

    Args:
        step: Step size. The last step is shortened to end exactly at the final time.
        max_evaluations: Budget of right-hand-side evaluations.
    """

    _tableau = RUNGE_KUTTA_4
    _dense_kind = "hermite"
    _error_exponent = 0.0

    def __init__(self, step: float, *, max_evaluations: int = 10_000_000) -> None:
        if not (step > 0.0 and math.isfinite(step)):
            raise ValueError("step must be positive and finite")
        _check_evaluations(max_evaluations)
        self.step = step
        self._rtol = np.asarray(0.0)
        self._atol = np.asarray(0.0)
        self.first_step = None
        self.min_step = 0.0
        self.max_step = np.inf
        self.max_evaluations = max_evaluations
        self.derivative_error_control = False

    @property
    def _fixed_step(self) -> float | None:
        return self.step
