"""Release metadata: version numbers agree and the changelog lists the release.

Requirement 19.7.
"""
from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

import laskin

ROOT = Path(__file__).parents[2]


@pytest.mark.req("19.7")
def test_version_in_package_matches_pyproject() -> None:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert laskin.__version__ == data["project"]["version"]


@pytest.mark.req("19.7")
def test_changelog_lists_current_version_and_links() -> None:
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    version = re.escape(laskin.__version__)
    assert re.search(rf"^## \[{version}\] - \d{{4}}-\d{{2}}-\d{{2}}$", text, re.MULTILINE)
    assert re.search(rf"^\[{version}\]: https://", text, re.MULTILINE)
    assert re.search(rf"^\[Unreleased\]: .*/compare/v{version}\.\.\.HEAD$", text, re.MULTILINE)
    assert "## [Unreleased]" in text
