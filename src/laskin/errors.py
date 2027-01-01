"""Exceptions raised by Laskin.

Every Laskin-specific failure is a subclass of :class:`LaskinError` and carries
any partial result so callers can recover what was computed before the failure.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "BracketError",
    "ConvergenceError",
    "DimensionError",
    "LaskinError",
    "SingularMatrixError",
    "StepSizeError",
]


class LaskinError(Exception):
    """Base class for all Laskin-specific failures.

    Args:
        message: Human-readable description of the failure.
        partial_result: Whatever was computed before the failure, if anything.
    """

    def __init__(self, message: str, *, partial_result: Any = None) -> None:
        super().__init__(message)
        self.partial_result: Any = partial_result


class DimensionError(LaskinError, ValueError):
    """Array shapes do not match.

    Args:
        expected: The shape that was required.
        received: The shape that was supplied.
        context: Optional name of the argument or operation, prefixed to the message.
    """

    def __init__(
        self,
        expected: tuple[int, ...],
        received: tuple[int, ...],
        *,
        context: str | None = None,
    ) -> None:
        message = f"expected shape {expected}, received shape {received}"
        if context is not None:
            message = f"{context}: {message}"
        super().__init__(message)
        self.expected: tuple[int, ...] = expected
        self.received: tuple[int, ...] = received


class ConvergenceError(LaskinError):
    """An iterative method failed to converge, or an event is grazing.

    Args:
        message: Human-readable description of the failure.
        best_estimate: The best estimate reached. Also stored as ``partial_result``.
        iterations: Number of iterations performed.
    """

    def __init__(self, message: str, *, best_estimate: Any, iterations: int) -> None:
        super().__init__(message, partial_result=best_estimate)
        self.best_estimate: Any = best_estimate
        self.iterations: int = iterations


class SingularMatrixError(LaskinError):
    """A matrix cannot be solved or factorized.

    Args:
        message: Human-readable description of the failure.
        rank: Numerical rank of the matrix, or ``None`` when it is not known.
    """

    def __init__(self, message: str, *, rank: int | None = None) -> None:
        super().__init__(message)
        self.rank: int | None = rank


class BracketError(LaskinError, ValueError):
    """A root is not bracketed by the given interval.

    Args:
        message: Human-readable description of the failure.
        interval: The ``(lower, upper)`` ends of the interval.
        values: Function values at the two ends of the interval.
    """

    def __init__(
        self,
        message: str,
        *,
        interval: tuple[float, float],
        values: tuple[float, float],
    ) -> None:
        super().__init__(message)
        self.interval: tuple[float, float] = interval
        self.values: tuple[float, float] = values


class StepSizeError(LaskinError):
    """The ODE step size became too small to continue.

    Args:
        message: Human-readable description of the failure.
        time: Last valid time reached.
        state: State at that time. Together with ``time`` it is the partial result.
    """

    def __init__(self, message: str, *, time: float, state: Any) -> None:
        super().__init__(message, partial_result=(time, state))
        self.time: float = time
        self.state: Any = state
