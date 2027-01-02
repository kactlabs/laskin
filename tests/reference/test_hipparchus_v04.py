"""Agreement with Hipparchus 5.0 for the v0.4 features: FFT and related transforms (Requirement
15), clustering (16), Taylor derivatives (2) and the multistep ODE methods (3), Requirements
18.7 and 18.8.

Each test loads a JSON file written by ``tests/reference/generator`` and compares within the
tolerance stored in that file. Tests skip when the file is absent.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from laskin import cluster, fft, ode
from laskin.diff import Taylor

from .conftest import load_reference

Array = np.ndarray[Any, Any]


def _signal(n: int, phase: float) -> Array:
    i = np.arange(n)
    return np.asarray(np.sin(0.7 * i + phase) + 0.5 * np.cos(2.3 * i) + 0.01 * i)


def _close_to_max(got: Array, want: Array, rel: float) -> None:
    scale = max(float(np.max(np.abs(want))), 1.0)
    assert float(np.max(np.abs(got - want))) <= rel * scale


# ---------------------------------------------------------------- Requirement 15
@pytest.mark.req("18.7")
def test_fft_matches_hipparchus() -> None:
    data = load_reference("fft.json")
    rel = data["tolerance"]["rel_to_max"]
    for c in (c for c in data["cases"] if c["kind"] == "dft_real"):
        got = fft.fft(_signal(c["n"], c["phase"]))
        _close_to_max(got, np.array(c["re"]) + 1j * np.array(c["im"]), rel)
    (c,) = (c for c in data["cases"] if c["kind"] == "dft_complex")
    z = _signal(c["n"], c["phase_re"]) + 1j * _signal(c["n"], c["phase_im"])
    _close_to_max(fft.fft(z), np.array(c["forward_re"]) + 1j * np.array(c["forward_im"]), rel)
    # Both libraries scale the inverse by 1/n.
    inverse = fft.ifft(z)
    _close_to_max(inverse, np.array(c["inverse_re"]) + 1j * np.array(c["inverse_im"]), rel)


@pytest.mark.req("18.7")
def test_dct1_dst1_hadamard_match_hipparchus() -> None:
    data = load_reference("fft.json")
    rel = data["tolerance"]["rel_to_max"]
    for c in (c for c in data["cases"] if c["kind"] == "dct1"):
        # Hipparchus STANDARD_DCT_I is half of the unscaled type 1 transform.
        got = fft.dct(_signal(c["n"], c["phase"]), type=1) / 2.0
        _close_to_max(got, np.array(c["y"]), rel)
    for c in (c for c in data["cases"] if c["kind"] == "dst1"):
        x = _signal(c["n"], c["phase"])[1:]
        got = fft.dst(x, type=1) / 2.0
        want = np.array(c["y"])
        assert want[0] == 0.0
        _close_to_max(got, want[1:], rel)
    for c in (c for c in data["cases"] if c["kind"] == "hadamard"):
        _close_to_max(fft.hadamard(_signal(c["n"], c["phase"])), np.array(c["y"]), rel)


# ---------------------------------------------------------------- Requirement 16
def _canonical(labels: Array) -> list[int]:
    """Renumber clusters by first appearance. Noise (-1) stays -1."""
    remap: dict[int, int] = {}
    out = []
    for v in labels.tolist():
        if v < 0:
            out.append(-1)
        else:
            out.append(remap.setdefault(v, len(remap)))
    return out


def _order_by_label(labels: Array, values: Array) -> Array:
    """Reorder rows (one per Laskin cluster) to the first-appearance numbering."""
    seen: list[int] = []
    for v in labels.tolist():
        if v >= 0 and v not in seen:
            seen.append(v)
    return np.asarray(values[seen])


@pytest.mark.req("18.7")
def test_clustering_matches_hipparchus() -> None:
    data = load_reference("cluster.json")
    tol = data["tolerance"]
    by_kind = {c["kind"]: c for c in data["cases"]}

    c = by_kind["kmeans"]
    res = cluster.kmeans(np.array(c["points"]), c["k"], np.random.default_rng(1))
    assert _canonical(res.labels) == c["labels"]
    centers = _order_by_label(res.labels, res.centers)
    # The file stores, per point, the centre of its cluster.
    want = np.array(c["centers"])
    np.testing.assert_allclose(centers[c["labels"]], want[c["labels"]], atol=tol["centers_abs"])

    c = by_kind["fuzzy_kmeans"]
    fres = cluster.fuzzy_kmeans(
        np.array(c["points"]), c["k"], np.random.default_rng(1), m=c["fuzziness"], tol=1e-12
    )
    assert _canonical(fres.labels) == c["labels"]
    np.testing.assert_allclose(
        _order_by_label(fres.labels, fres.centers), c["centers"], atol=tol["fuzzy_centers_abs"]
    )
    seen: list[int] = []
    for v in fres.labels.tolist():
        if v not in seen:
            seen.append(v)
    np.testing.assert_allclose(
        fres.memberships[:, seen], c["memberships"], atol=tol["memberships_abs"]
    )

    c = by_kind["dbscan"]
    # Laskin min_samples counts the point itself. The data does not depend on the convention.
    dres = cluster.dbscan(np.array(c["points"]), c["eps"], c["min_pts"])
    assert _canonical(dres.labels) == c["labels"]


# ---------------------------------------------------------------- Requirement 2
@pytest.mark.req("18.7")
def test_taylor_derivatives_match_hipparchus() -> None:
    data = load_reference("taylor.json")
    tol = data["tolerance"]
    for case in data["cases"]:
        xv, yv, zv = Taylor.variables(np.array(case["x"]), order=case["order"])
        f: Any
        if case["function"] == 0:
            f = np.exp(xv * yv) * np.sin(zv) + xv**3 / (yv + 2.0)
        else:
            f = (np.log(np.sqrt(xv * xv + yv * yv)) + np.arctan2(yv, xv)) * (np.cos(zv) + 2.0)
        for d in case["derivatives"]:
            got = float(f.derivative(d["alpha"]))
            assert got == pytest.approx(d["value"], rel=tol["rel"], abs=tol["abs"]), (
                case["function"],
                d["alpha"],
            )


# ---------------------------------------------------------------- Requirement 3
def _oscillator(t: float, y: Any) -> Any:
    return np.array([y[1], -y[0]])


def _kepler(t: float, y: Any) -> Any:
    r = float(np.linalg.norm(y[:3]))
    return np.concatenate([y[3:], -3.986004418e14 * y[:3] / r**3])


@pytest.mark.req("18.7")
def test_multistep_ode_methods_match_hipparchus() -> None:
    data = load_reference("ode_multistep.json")
    for case in data["cases"]:
        y0 = np.array(case["y0"])
        if case["method"] == "gbs" and y0.size == 6:
            atol = np.array([1e-6, 1e-6, 1e-6, 1e-9, 1e-9, 1e-9])
            solver: Any = ode.GraggBulirschStoer(rtol=1e-12, atol=atol)
        elif case["method"] == "gbs":
            solver = ode.GraggBulirschStoer(rtol=1e-12, atol=1e-12)
        elif case["method"] == "adams_bashforth_6":
            solver = ode.AdamsBashforth(rtol=1e-11, atol=1e-11, order=6)
        else:
            solver = ode.AdamsMoulton(rtol=1e-11, atol=1e-11, order=6)
        rhs = _kepler if y0.size == 6 else _oscillator
        res = solver.solve(rhs, (case["t0"], case["t1"]), y0)
        err = np.abs(np.asarray(res.y) - np.array(case["y1"]))
        limit = np.array(case["tolerance"]["abs"])
        assert np.all(err <= limit), (case["label"], err.tolist(), limit.tolist())


@pytest.mark.req("18.7")
def test_v04_reference_files_record_provenance() -> None:
    for name in ("fft.json", "taylor.json", "ode_multistep.json", "cluster.json"):
        data = load_reference(name)
        assert data["algorithm"]
        assert isinstance(data["differences"], list) and data["differences"]


@pytest.mark.req("18.8")
def test_suite_does_not_need_java(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing data file skips the test. Nothing in the suite or in CI calls Java."""
    from pathlib import Path

    from . import conftest

    monkeypatch.setattr(conftest, "DATA_DIR", tmp_path)
    with pytest.raises(pytest.skip.Exception):
        conftest.load_reference("fft.json")
    tests_dir = Path(__file__).parents[1]
    for path in tests_dir.rglob("*.py"):
        if path.name == "test_hipparchus_v04.py":
            continue
        text = path.read_text(encoding="utf-8")
        assert "subprocess" not in text, path
    ci = (tests_dir.parent / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "setup-java" not in ci
