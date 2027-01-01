"""Unit tests for :mod:`laskin.errors`."""

from __future__ import annotations

import numpy as np
import pytest

from laskin.errors import (
    BracketError,
    ConvergenceError,
    DimensionError,
    LaskinError,
    SingularMatrixError,
    StepSizeError,
)

SUBCLASSES = [
    DimensionError,
    ConvergenceError,
    SingularMatrixError,
    BracketError,
    StepSizeError,
]


@pytest.mark.req("17.6")
def test_base_carries_partial_result() -> None:
    partial = np.array([1.0, 2.0])
    err = LaskinError("boom", partial_result=partial)
    assert str(err) == "boom"
    assert err.partial_result is partial


@pytest.mark.req("17.6")
def test_base_partial_result_defaults_to_none() -> None:
    assert LaskinError("boom").partial_result is None


@pytest.mark.req("17.6")
@pytest.mark.parametrize("cls", SUBCLASSES)
def test_all_are_laskin_errors(cls: type[Exception]) -> None:
    assert issubclass(cls, LaskinError)


@pytest.mark.req("17.6")
def test_value_error_inheritance() -> None:
    assert issubclass(DimensionError, ValueError)
    assert issubclass(BracketError, ValueError)
    assert not issubclass(ConvergenceError, ValueError)
    assert not issubclass(SingularMatrixError, ValueError)
    assert not issubclass(StepSizeError, ValueError)


@pytest.mark.req("17.6")
def test_convergence_error_data() -> None:
    err = ConvergenceError("no convergence", best_estimate=1.5, iterations=40)
    assert err.best_estimate == 1.5
    assert err.iterations == 40
    assert err.partial_result == 1.5
    assert str(err) == "no convergence"


@pytest.mark.req("17.6")
def test_singular_matrix_error_data() -> None:
    err = SingularMatrixError("singular", rank=2)
    assert err.rank == 2
    assert SingularMatrixError("singular").rank is None


@pytest.mark.req("17.6")
def test_bracket_error_data() -> None:
    err = BracketError("not bracketed", interval=(0.0, 1.0), values=(2.0, 3.0))
    assert err.interval == (0.0, 1.0)
    assert err.values == (2.0, 3.0)
    assert isinstance(err, ValueError)


@pytest.mark.req("17.6")
def test_step_size_error_data() -> None:
    y = np.array([1.0, 0.0])
    err = StepSizeError("step too small", time=3.0, state=y)
    assert err.time == 3.0
    assert err.state is y
    assert err.partial_result == (3.0, y)


@pytest.mark.req("17.7")
def test_dimension_error_names_both_shapes() -> None:
    err = DimensionError(expected=(3, 3), received=(2, 3))
    assert err.expected == (3, 3)
    assert err.received == (2, 3)
    assert "(3, 3)" in str(err)
    assert "(2, 3)" in str(err)


@pytest.mark.req("17.7")
def test_dimension_error_with_context_and_valueerror() -> None:
    with pytest.raises(ValueError, match=r"matrix A.*\(4,\).*\(5,\)"):
        raise DimensionError(expected=(4,), received=(5,), context="matrix A")


@pytest.mark.req("17.6")
def test_dimension_error_caught_as_laskin_error() -> None:
    with pytest.raises(LaskinError):
        raise DimensionError(expected=(1,), received=(2,))
