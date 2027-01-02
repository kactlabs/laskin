"""Property 13: Transforms can be undone.

**Property 13: Transforms can be undone.**
**Validates: Requirements 15.1, 15.2**

A transform followed by its inverse with the same ``norm`` recovers the input for ``fft``,
``rfft``, ``dct``, ``dst`` (types 1 to 4) and ``hadamard``, in every normalization mode.

Generators and tolerances
-------------------------
Samples are finite floats in ``[-1e3, 1e3]`` without subnormals, in vectors of length 1 to 64
(lengths 2 to 64 for DCT type 1, powers of two for the Hadamard transform). Complex inputs for
``fft`` and ``hadamard`` have independent real and imaginary parts. The error is
``max|y - x| / max|x|`` (the vector scale, so a tiny entry next to a large one is not judged
on its own), which must be below 1e-12. ``irfft`` gets ``n`` explicitly so odd lengths work.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from laskin.fft import (
    dct,
    dst,
    fft,
    hadamard,
    idct,
    idst,
    ifft,
    ihadamard,
    irfft,
    rfft,
)

Norm = Literal["backward", "ortho", "forward"]
Kind = Literal[1, 2, 3, 4]

_SETTINGS = settings(max_examples=150, deadline=None)
_TOL = 1e-12

_norms = st.sampled_from(["backward", "ortho", "forward"])
_kinds = st.sampled_from([1, 2, 3, 4])
_value = st.floats(min_value=-1e3, max_value=1e3, allow_nan=False, allow_subnormal=False)


def _real(min_size: int, max_size: int) -> st.SearchStrategy[NDArray[np.float64]]:
    return st.lists(_value, min_size=min_size, max_size=max_size).map(
        lambda v: np.array(v, dtype=np.float64)
    )


def _complex(min_size: int, max_size: int) -> st.SearchStrategy[NDArray[np.complex128]]:
    return st.lists(st.tuples(_value, _value), min_size=min_size, max_size=max_size).map(
        lambda v: np.array([complex(a, b) for a, b in v], dtype=np.complex128)
    )


def _pow2_real() -> st.SearchStrategy[NDArray[np.float64]]:
    return st.integers(min_value=0, max_value=6).flatmap(lambda k: _real(2**k, 2**k))


def _pow2_complex() -> st.SearchStrategy[NDArray[np.complex128]]:
    return st.integers(min_value=0, max_value=6).flatmap(lambda k: _complex(2**k, 2**k))


def _err(y: NDArray[Any], x: NDArray[Any]) -> float:
    scale = max(float(np.max(np.abs(x))), 1e-300)
    return float(np.max(np.abs(y - x))) / scale


# Feature: laskin, Property 13
@pytest.mark.req("15.1")
@pytest.mark.req("15.2")
@_SETTINGS
@given(x=_complex(1, 64), norm=_norms)
def test_property_13_fft_round_trip(x: NDArray[np.complex128], norm: Norm) -> None:
    """Property 13: ifft(fft(x)) recovers x in every norm mode."""
    assert _err(ifft(fft(x, norm=norm), norm=norm), x) < _TOL


# Feature: laskin, Property 13
@pytest.mark.req("15.1")
@pytest.mark.req("15.2")
@_SETTINGS
@given(x=_real(1, 64), norm=_norms)
def test_property_13_rfft_round_trip(x: NDArray[np.float64], norm: Norm) -> None:
    """Property 13: irfft(rfft(x), n) recovers x in every norm mode."""
    y = irfft(rfft(x, norm=norm), n=x.shape[0], norm=norm)
    assert _err(y, x) < _TOL


# Feature: laskin, Property 13
@pytest.mark.req("15.1")
@pytest.mark.req("15.2")
@_SETTINGS
@given(x=_real(2, 64), kind=_kinds, norm=_norms)
def test_property_13_dct_round_trip(x: NDArray[np.float64], kind: Kind, norm: Norm) -> None:
    """Property 13: idct(dct(x)) recovers x for types 1 to 4 in every norm mode."""
    assert _err(idct(dct(x, type=kind, norm=norm), type=kind, norm=norm), x) < _TOL


# Feature: laskin, Property 13
@pytest.mark.req("15.1")
@pytest.mark.req("15.2")
@_SETTINGS
@given(x=_real(1, 64), kind=_kinds, norm=_norms)
def test_property_13_dst_round_trip(x: NDArray[np.float64], kind: Kind, norm: Norm) -> None:
    """Property 13: idst(dst(x)) recovers x for types 1 to 4 in every norm mode."""
    assert _err(idst(dst(x, type=kind, norm=norm), type=kind, norm=norm), x) < _TOL


# Feature: laskin, Property 13
@pytest.mark.req("15.1")
@pytest.mark.req("15.2")
@_SETTINGS
@given(x=st.one_of(_pow2_real(), _pow2_complex()), norm=_norms)
def test_property_13_hadamard_round_trip(x: NDArray[Any], norm: Norm) -> None:
    """Property 13: ihadamard(hadamard(x)) recovers x in every norm mode."""
    assert _err(ihadamard(hadamard(x, norm=norm), norm=norm), x) < _TOL
