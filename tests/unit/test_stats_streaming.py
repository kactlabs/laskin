"""Unit tests for streaming statistics with merging (task 12.2, requirement 9.2)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from laskin import stats
from laskin.errors import DimensionError

DATA = np.random.default_rng(7).normal(1.0e3, 5.0, 10_000)


@pytest.mark.req("9.2")
def test_single_chunk_matches_numpy() -> None:
    s = stats.running_stats(DATA)
    assert s.n == DATA.size
    np.testing.assert_allclose(s.mean, np.mean(DATA), rtol=1e-12)
    np.testing.assert_allclose(s.variance, np.var(DATA, ddof=1), rtol=1e-12)
    np.testing.assert_allclose(s.std, np.std(DATA, ddof=1), rtol=1e-12)


@pytest.mark.req("9.2")
@pytest.mark.parametrize("n_chunks", [2, 7, 100, 5000])
def test_chunked_update_matches_single_pass(n_chunks: int) -> None:
    state = stats.running_stats([])
    for chunk in np.array_split(DATA, n_chunks):
        state = stats.update_stats(state, chunk)
    np.testing.assert_allclose(state.mean, np.mean(DATA), rtol=1e-12)
    np.testing.assert_allclose(state.variance, np.var(DATA, ddof=1), rtol=1e-12)


@pytest.mark.req("9.2")
def test_merge_matches_single_pass_and_is_symmetric() -> None:
    a, b = DATA[:123], DATA[123:]
    sa, sb = stats.running_stats(a), stats.running_stats(b)
    for merged in (stats.merge_stats(sa, sb), stats.merge_stats(sb, sa)):
        assert merged.n == DATA.size
        np.testing.assert_allclose(merged.mean, np.mean(DATA), rtol=1e-12)
        np.testing.assert_allclose(merged.variance, np.var(DATA, ddof=1), rtol=1e-12)


@pytest.mark.req("9.2")
def test_merge_with_empty_and_inputs_unchanged() -> None:
    s = stats.running_stats(DATA[:10])
    empty = stats.running_stats([])
    assert stats.merge_stats(s, empty) == s
    assert stats.merge_stats(empty, s) == s
    assert stats.merge_stats(empty, empty) == empty
    assert s == stats.running_stats(DATA[:10])


@pytest.mark.req("9.2")
def test_results_frozen() -> None:
    s = stats.running_stats(DATA[:5])
    assert not hasattr(s, "__dict__")
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.n = 0  # type: ignore[misc]


@pytest.mark.req("9.2")
def test_variance_needs_two_observations() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        _ = stats.running_stats([1.0]).variance
    with pytest.raises(ValueError, match="no observations"):
        _ = stats.running_stats([]).mean


@pytest.mark.req("9.2")
def test_shape_and_finiteness_errors() -> None:
    with pytest.raises(DimensionError):
        stats.running_stats(np.ones((3, 2)))
    with pytest.raises(DimensionError):
        stats.update_stats(stats.running_stats([1.0, 2.0]), np.ones((2, 2)))
    with pytest.raises(ValueError, match="finite"):
        stats.running_stats([1.0, float("nan")])
