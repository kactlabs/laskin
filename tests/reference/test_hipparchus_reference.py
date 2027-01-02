"""Agreement with Hipparchus 5.0 reference data (Requirements 18.7 and 18.8).

Each test loads a JSON file written by ``tests/reference/generator`` and compares within the
tolerance stored in that file. Tests skip when the file is absent.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

import laskin
from laskin import diff, linalg, ode, roots

from .conftest import load_reference


@pytest.mark.req("18.7")
def test_linalg_matches_hipparchus() -> None:
    data = load_reference("linalg.json")
    atol = data["tolerance"]["abs"]
    for case in data["cases"]:
        a = np.array(case["a"])
        if "solve" in case:
            b = np.array(case["b"])
            np.testing.assert_allclose(linalg.solve(a, b), case["solve"], atol=atol, rtol=0)
            assert linalg.det(a) == pytest.approx(case["det"], abs=atol)
            np.testing.assert_allclose(linalg.inv(a), case["inverse"], atol=atol, rtol=0)
            s = linalg.svd(a).s
            expected_s = np.sort(case["singular_values"])[::-1]
            np.testing.assert_allclose(np.sort(s)[::-1], expected_s, atol=atol, rtol=0)
            assert linalg.cond(a) == pytest.approx(case["cond"], rel=1e-9)
        else:
            np.testing.assert_allclose(linalg.cholesky(a), case["cholesky_l"], atol=atol, rtol=0)
            values = np.sort(linalg.eigh(a).values)
            np.testing.assert_allclose(values, np.sort(case["eigenvalues"]), atol=atol, rtol=0)


def _diff_function(k: int, x: Any) -> Any:
    if k == 0:
        return x[0] * laskin.sin(x[1]) + laskin.exp(x[0] * x[1])
    if k == 1:
        return laskin.log(1.0 + x[0] * x[0]) / (1.0 + x[1] * x[1]) + laskin.atan2(x[1], x[0])
    return laskin.sqrt(x[0] * x[0] + x[1] * x[1]) * laskin.cosh(x[0] - x[1])


@pytest.mark.req("18.7")
def test_derivatives_match_hipparchus() -> None:
    data = load_reference("diff.json")
    tol = data["tolerance"]
    for case in data["cases"]:
        k, x = case["function"], np.array(case["x"])

        def f(v: Any, k: int = k) -> Any:
            return _diff_function(k, v)

        kw = {"rtol": tol["rel"], "atol": tol["abs"]}
        np.testing.assert_allclose(diff.gradient(f, x), case["gradient"], **kw)
        np.testing.assert_allclose(diff.hessian(f, x), case["hessian"], **kw)


@pytest.mark.req("18.7")
def test_roots_match_hipparchus() -> None:
    data = load_reference("roots.json")
    atol = data["tolerance"]["abs"]
    fns = [lambda x: x**3 - 2.0 * x - 5.0, lambda x: math.cos(x) - x]
    dfns = [lambda x: 3.0 * x * x - 2.0, lambda x: -math.sin(x) - 1.0]
    for case in data["cases"]:
        k, (lo, hi) = case["function"], case["bracket"]
        f, df = fns[k], dfns[k]
        method = case["method"]
        if method == "brent":
            got = roots.brent(f, lo, hi, xtol=1e-12).x
        elif method == "bisection":
            got = roots.bisect(f, lo, hi, xtol=1e-12).x
        elif method == "secant":
            got = roots.secant(f, lo, hi, xtol=1e-12).x
        else:
            got = roots.newton(f, 0.5 * (lo + hi), df=df, xtol=1e-12).x
        assert got == pytest.approx(case["root"], abs=atol), (case["expression"], method)


def _oscillator(t: float, y: Any) -> Any:
    return np.array([y[1], -y[0]])


def _kepler(t: float, y: Any) -> Any:
    r = float(np.linalg.norm(y[:3]))
    return np.concatenate([y[3:], -3.986004418e14 * y[:3] / r**3])


_SOLVERS: dict[str, Any] = {"rk4": None, "dp54": ode.DormandPrince54, "dp853": ode.DormandPrince853}


@pytest.mark.req("18.7")
def test_ode_fixed_and_adaptive_match_hipparchus() -> None:
    data = load_reference("ode.json")
    for case in data["cases"]:
        if "kind" in case:
            continue
        y0 = np.array(case["y0"])
        if case["method"] == "rk4":
            solver: Any = ode.RungeKutta4(0.01)
        elif case["label"].startswith("Kepler"):
            atol = np.array([1e-6, 1e-6, 1e-6, 1e-9, 1e-9, 1e-9])
            solver = ode.DormandPrince853(rtol=1e-12, atol=atol)
        else:
            tol = 1e-12 if case["method"] == "dp853" else 1e-9
            solver = _SOLVERS[case["method"]](rtol=tol, atol=tol)
        rhs = _kepler if y0.size == 6 else _oscillator
        res = solver.solve(rhs, (case["t0"], case["t1"]), y0)
        err = np.abs(np.asarray(res.y) - np.array(case["y1"]))
        limit = np.array(case["tolerance"]["abs"])
        assert np.all(err <= limit), (case["label"], err.tolist(), limit.tolist())


@pytest.mark.req("18.7")
def test_ode_events_match_hipparchus() -> None:
    data = load_reference("ode.json")
    cases = [c for c in data["cases"] if "kind" in c]
    assert cases
    for case in cases:
        g, y0 = case["g"], np.array(case["y0"])
        tol = case["tolerance"]

        def rhs(t: float, y: Any, g: float = g) -> Any:
            return np.array([y[1], -g])

        solver = ode.DormandPrince853(rtol=1e-12, atol=1e-12)
        if case["kind"] == "event_stop":
            ev = ode.Event(
                lambda t, y: y[0],
                action=ode.Action.STOP,
                direction="decreasing",
                time_tolerance=1e-12,
            )
            res = solver.solve(rhs, (0.0, 5.0), y0, events=[ev])
            assert res.status == "stopped_by_event"
            assert res.t == pytest.approx(case["t_event"], abs=tol["abs_time"])
            assert res.y[1] == pytest.approx(case["y_end"][1], abs=tol["abs_state"])
        else:
            e = case["restitution"]

            def _bounce(t: float, y: Any, e: float = e) -> Any:
                return np.array([y[0], -e * y[1]])

            ev = ode.Event(
                lambda t, y: y[0],
                action=ode.Action.RESET_STATE,
                direction="decreasing",
                reset=_bounce,
                time_tolerance=1e-12,
            )
            res = solver.solve(rhs, (0.0, case["t1"]), y0, events=[ev])
            np.testing.assert_allclose(
                [r.t for r in res.events], case["event_times"], atol=tol["abs_time"], rtol=0
            )
            np.testing.assert_allclose(res.y, case["y1"], atol=tol["abs_state"], rtol=0)


@pytest.mark.req("18.7")
def test_every_reference_file_records_provenance() -> None:
    for name in ("linalg.json", "diff.json", "roots.json", "ode.json"):
        data = load_reference(name)
        assert data["algorithm"]
        assert isinstance(data["differences"], list) and data["differences"]
