"""Shared pytest configuration.

The ``req`` marker is registered in pyproject.toml. Use it as
``@pytest.mark.req("4.7")`` to link a test to an acceptance criterion.
"""

from __future__ import annotations

import pytest


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Reject ``req`` markers that do not carry a criterion id."""
    for item in items:
        for marker in item.iter_markers(name="req"):
            if not marker.args or not all(isinstance(a, str) for a in marker.args):
                raise pytest.UsageError(
                    f'{item.nodeid}: @pytest.mark.req needs string ids, e.g. req("4.7")'
                )
