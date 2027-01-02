"""Unit tests for ``laskin.fft`` (task 22.1)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
import scipy.linalg as sla

from laskin.errors import DimensionError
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
from laskin.fft._common import Norm, TransformType

NORMS: list[Norm] = ["backward", "ortho", "forward"]
RNG = np.random.default_rng(7)


def _rel(a: npt.NDArray[Any], b: npt.NDArray[Any]) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


@pytest.mark.req("15.1")
@pytest.mark.req("15.2")
@pytest.mark.parametrize("norm", NORMS)
@pytest.mark.parametrize("n", [1, 2, 7, 16, 100, 127])
def test_complex_fft_round_trip(n: int, norm: Norm) -> None:
    x = RNG.normal(size=n) + 1j * RNG.normal(size=n)
    assert _rel(ifft(fft(x, norm=norm), norm=norm), x) < 1e-12


@pytest.mark.req("15.1")
@pytest.mark.req("15.2")
@pytest.mark.parametrize("norm", NORMS)
@pytest.mark.parametrize("n", [2, 5, 8, 33])
def test_real_fft_round_trip(n: int, norm: Norm) -> None:
    x = RNG.normal(size=(3, n))
    y = rfft(x, norm=norm)
    assert y.shape == (3, n // 2 + 1)
    assert _rel(irfft(y, n=n, norm=norm), x) < 1e-12


@pytest.mark.req("15.2")
def test_fft_normalization_conventions() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    n = x.size
    dft = np.fft.fft(x)
    np.testing.assert_allclose(fft(x), dft)
    np.testing.assert_allclose(fft(x, norm="forward"), dft / n)
    np.testing.assert_allclose(fft(x, norm="ortho"), dft / np.sqrt(n))
    np.testing.assert_allclose(ifft(dft), x)
    np.testing.assert_allclose(ifft(dft / n, norm="forward"), x)


@pytest.mark.req("15.3")
@pytest.mark.parametrize("n", [1, 3, 6, 7, 11, 13, 1000])
def test_fft_accepts_any_length(n: int) -> None:
    x = RNG.normal(size=n)
    np.testing.assert_allclose(fft(x), np.fft.fft(x), atol=1e-10)


@pytest.mark.req("15.1")
@pytest.mark.req("15.2")
@pytest.mark.parametrize("norm", NORMS)
@pytest.mark.parametrize("kind", [1, 2, 3, 4])
@pytest.mark.parametrize("n", [2, 5, 16, 31])
def test_dct_dst_round_trip(n: int, kind: TransformType, norm: Norm) -> None:
    x = RNG.normal(size=(2, n))
    assert _rel(idct(dct(x, type=kind, norm=norm), type=kind, norm=norm), x) < 1e-12
    assert _rel(idst(dst(x, type=kind, norm=norm), type=kind, norm=norm), x) < 1e-12


@pytest.mark.req("15.2")
def test_dct_ortho_is_orthonormal() -> None:
    x = RNG.normal(size=9)
    assert np.linalg.norm(dct(x, norm="ortho")) == pytest.approx(np.linalg.norm(x), rel=1e-13)
    assert np.linalg.norm(dst(x, norm="ortho")) == pytest.approx(np.linalg.norm(x), rel=1e-13)


@pytest.mark.req("15.3")
def test_dct_dst_any_length() -> None:
    for n in (3, 7, 10):
        assert dct(RNG.normal(size=n)).shape == (n,)
        assert dst(RNG.normal(size=n)).shape == (n,)


@pytest.mark.req("15.1")
@pytest.mark.req("15.2")
@pytest.mark.parametrize("norm", NORMS)
@pytest.mark.parametrize("n", [1, 2, 4, 64, 1024])
def test_hadamard_round_trip(n: int, norm: Norm) -> None:
    x = RNG.normal(size=n)
    assert _rel(ihadamard(hadamard(x, norm=norm), norm=norm), x) < 1e-12


@pytest.mark.req("15.2")
def test_hadamard_matches_matrix_and_norms() -> None:
    n = 8
    h = sla.hadamard(n).astype(float)
    x = RNG.normal(size=(3, n))
    np.testing.assert_allclose(hadamard(x), x @ h.T, atol=1e-12)
    np.testing.assert_allclose(hadamard(x, norm="forward"), x @ h.T / n, atol=1e-12)
    np.testing.assert_allclose(hadamard(x, norm="ortho"), x @ h.T / np.sqrt(n), atol=1e-12)
    np.testing.assert_allclose(ihadamard(x), x @ h.T / n, atol=1e-12)


def test_hadamard_axis_and_complex() -> None:
    n = 4
    h = sla.hadamard(n).astype(float)
    x = RNG.normal(size=(n, 3)) + 1j * RNG.normal(size=(n, 3))
    np.testing.assert_allclose(hadamard(x, axis=0), h @ x, atol=1e-12)


def test_hadamard_integer_input_and_no_mutation() -> None:
    x = np.array([1, 0, 1, 0])
    out = hadamard(x)
    assert out.dtype == np.float64
    np.testing.assert_array_equal(x, [1, 0, 1, 0])


@pytest.mark.req("15.3")
@pytest.mark.parametrize("n", [0, 3, 5, 6, 12, 100])
def test_hadamard_rejects_non_power_of_two(n: int) -> None:
    with pytest.raises(DimensionError, match="power of two"):
        hadamard(np.ones(n))
    with pytest.raises(DimensionError):
        ihadamard(np.ones(n))


@pytest.mark.req("15.3")
def test_hadamard_error_reports_shapes_on_axis() -> None:
    with pytest.raises(DimensionError) as info:
        hadamard(np.ones((5, 3)), axis=0)
    assert info.value.expected == (8, 3)
    assert info.value.received == (5, 3)


@pytest.mark.req("15.2")
def test_invalid_norm_rejected() -> None:
    funcs: list[Callable[..., object]] = [
        fft, ifft, rfft, irfft, dct, idct, dst, idst, hadamard, ihadamard
    ]
    for func in funcs:
        with pytest.raises(ValueError, match="norm"):
            func([1.0, 2.0], norm="bogus")


def test_invalid_inputs_rejected() -> None:
    with pytest.raises(ValueError, match="NaN"):
        fft([1.0, np.nan])
    with pytest.raises(ValueError, match="real"):
        rfft([1.0 + 1.0j, 2.0])
    with pytest.raises(ValueError, match="type"):
        dct([1.0, 2.0], type=5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n must"):
        fft([1.0, 2.0], n=0)
    with pytest.raises(ValueError, match="dimension"):
        hadamard(1.0)
