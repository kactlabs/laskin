"""Smoke test: the package imports and exposes a version."""

from __future__ import annotations

import pytest

import laskin


@pytest.mark.req("19.1")
def test_package_has_version() -> None:
    assert isinstance(laskin.__version__, str)
    assert laskin.__version__
