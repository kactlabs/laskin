"""Every public function has a complete docstring whose example runs (requirement 19.5)."""

from __future__ import annotations

import doctest
import importlib
import inspect
from collections.abc import Callable
from typing import Any

import pytest

from laskin.ode import DormandPrince54, DormandPrince853, RungeKutta4

PUBLIC_MODULES = [
    "laskin",
    "laskin.diff",
    "laskin.linalg",
    "laskin.roots",
    "laskin.ode",
    "laskin.fit",
    "laskin.stats",
    "laskin.geometry",
    "laskin.special",
    "laskin.fft",
    "laskin.cluster",
]
REQUIRED_SECTIONS = ("Args:", "Returns:", "Raises:", "Example:", "Reference:")


def _public_callables() -> list[tuple[str, Callable[..., Any]]]:
    found: dict[int, tuple[str, Callable[..., Any]]] = {}
    for module_name in PUBLIC_MODULES:
        module = importlib.import_module(module_name)
        for name in module.__all__:
            obj = getattr(module, name)
            if inspect.isfunction(obj):
                found[id(obj)] = (f"{module_name}.{name}", obj)
    for cls in (RungeKutta4, DormandPrince54, DormandPrince853):
        found[id(cls.solve)] = (f"laskin.ode.{cls.__name__}.solve", cls.solve)
    return sorted(found.values(), key=lambda item: item[0])


PUBLIC = _public_callables()
IDS = [name for name, _ in PUBLIC]


def test_public_functions_are_discovered() -> None:
    assert len(PUBLIC) >= 45


@pytest.mark.req("19.5")
@pytest.mark.parametrize(("name", "func"), PUBLIC, ids=IDS)
def test_docstring_has_required_sections(name: str, func: Callable[..., Any]) -> None:
    doc = inspect.getdoc(func)
    assert doc, f"{name} has no docstring"
    missing = [s for s in REQUIRED_SECTIONS if s not in doc]
    assert not missing, f"{name} docstring lacks {missing}"


@pytest.mark.req("19.5")
@pytest.mark.parametrize(("name", "func"), PUBLIC, ids=IDS)
def test_docstring_example_runs(name: str, func: Callable[..., Any]) -> None:
    tests = doctest.DocTestFinder(recurse=False).find(func, name)
    assert tests
    runner = doctest.DocTestRunner(optionflags=doctest.ELLIPSIS)
    for test in tests:
        assert test.examples, f"{name} has no doctest example"
        runner.run(test)
    result = runner.summarize(verbose=False)
    assert result.attempted > 0
    assert result.failed == 0, f"{name}: {result.failed} doctest failure(s)"
