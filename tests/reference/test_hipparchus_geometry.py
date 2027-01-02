"""Agreement with Hipparchus 5.0 for Requirements 11 to 14 (geometry, interpolation,
quadrature, special functions), Requirements 18.7 and 18.8.

Each test loads a JSON file written by ``tests/reference/generator`` and compares within the
tolerance stored in that file. Tests skip when the file is absent.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from laskin import integrate, interpolate, special
from laskin.geometry import Rotation, SphericalRegion

from .conftest import load_reference

Array = np.ndarray[Any, Any]


def _cases(data: dict[str, Any], kind: str) -> list[dict[str, Any]]:
    found = [c for c in data["cases"] if c["kind"] == kind]
    assert found, f"no reference cases of kind {kind!r}"
    return found


# ---------------------------------------------------------------- Requirement 11
@pytest.mark.req("18.7")
def test_rotation_axis_angle_matches_hipparchus() -> None:
    data = load_reference("geometry.json")
    tol = data["tolerance"]["rotation"]
    for c in _cases(data, "rotation_axis_angle"):
        r = Rotation.from_axis_angle(c["axis"], c["angle"])
        q = np.array(c["quaternion"])
        # Hipparchus stores the conjugate (frame-transform) quaternion; Laskin keeps w >= 0.
        active = q * np.array([1.0, -1.0, -1.0, -1.0]) * (1.0 if q[0] >= 0 else -1.0)
        np.testing.assert_allclose(r.quaternion, active, atol=tol)
        np.testing.assert_allclose(r.as_matrix(), c["matrix"], atol=tol)
        np.testing.assert_allclose(r.apply(c["vector"]), c["rotated"], atol=tol)
        axis, angle = r.as_axis_angle()
        assert angle == pytest.approx(c["out_angle"], abs=tol)
        np.testing.assert_allclose(axis, c["out_axis"], atol=tol)


@pytest.mark.req("18.7")
def test_rotation_euler_matches_hipparchus() -> None:
    data = load_reference("geometry.json")
    tol = data["tolerance"]["rotation"]
    for c in _cases(data, "rotation_euler_zyx"):
        r = Rotation.from_euler(*c["angles"])
        np.testing.assert_allclose(r.as_matrix(), c["matrix"], atol=tol)
        np.testing.assert_allclose(r.apply(c["vector"]), c["rotated"], atol=tol)
        back = Rotation.from_matrix(c["matrix"]).as_euler()
        # The Euler triple is not unique when compared angle by angle, so compare rotations.
        np.testing.assert_allclose(Rotation.from_euler(*back).as_matrix(), c["matrix"], atol=tol)


def _check_region(region: SphericalRegion, expected: dict[str, Any], tol: dict[str, float]) -> None:
    assert region.area == pytest.approx(expected["area"], abs=tol["area_abs"])
    assert region.boundary_length == pytest.approx(
        expected["boundary_length"], abs=tol["length_abs"]
    )
    for probe in expected["probes"]:
        assert bool(region.contains(probe["p"])) == probe["inside"], probe["p"]


@pytest.mark.req("18.7")
def test_spherical_polygons_match_hipparchus() -> None:
    data = load_reference("geometry.json")
    tol = data["tolerance"]
    for c in _cases(data, "polygon"):
        _check_region(SphericalRegion.polygon(c["vertices"]), c["region"], tol)


@pytest.mark.req("18.7")
def test_spherical_set_operations_match_hipparchus() -> None:
    data = load_reference("geometry.json")
    tol = data["tolerance"]
    for c in _cases(data, "combine"):
        a = SphericalRegion.polygon(c["a"])
        b = SphericalRegion.polygon(c["b"])
        label = c["label"]
        for name, region in (
            ("region_a", a),
            ("region_b", b),
            ("union", a.union(b)),
            ("intersection", a.intersection(b)),
            ("difference", a.difference(b)),
            ("complement_a", a.complement()),
        ):
            try:
                _check_region(region, c[name], tol)
            except AssertionError as exc:  # add the case to the message
                raise AssertionError(f"{label}: {name}: {exc}") from exc


@pytest.mark.req("18.7")
def test_spherical_union_of_many_matches_hipparchus() -> None:
    data = load_reference("geometry.json")
    for c in _cases(data, "union_many"):
        regions = [SphericalRegion.polygon(r) for r in c["rings"]]
        union = regions[0]
        for r in regions[1:]:
            union = union.union(r)
        _check_region(union, c["union"], data["tolerance"])


# ---------------------------------------------------------------- Requirement 12
@pytest.mark.req("18.7")
def test_interpolation_matches_hipparchus() -> None:
    data = load_reference("interp.json")
    tol = data["tolerance"]
    kw = {"rtol": tol["rel"], "atol": tol["abs"]}
    for c in _cases(data, "linear"):
        f = interpolate.LinearInterpolator(c["x"], c["y"])
        np.testing.assert_allclose(f(c["query"]), c["expected"], **kw)
    for c in _cases(data, "akima"):
        # End slopes differ between the libraries (see "differences"): interior intervals only.
        f2 = interpolate.AkimaInterpolator(c["x"], c["y"])
        q, e = np.array(c["query"]), np.array(c["expected"])
        interior = (q >= c["x"][2]) & (q <= c["x"][-3])
        assert interior.sum() >= 3
        np.testing.assert_allclose(f2(q[interior]), e[interior], **kw)
    for c in _cases(data, "lagrange"):
        f3 = interpolate.LagrangeInterpolator(c["x"], c["y"])
        np.testing.assert_allclose(f3(c["query"]), c["expected"], **kw)
    for c in _cases(data, "hermite"):
        h = interpolate.HermiteInterpolator(c["x"], c["values"])
        np.testing.assert_allclose(h(c["query"]), c["expected"], **kw)
        np.testing.assert_allclose(h(c["query"], derivative=1), c["expected_derivative"], **kw)
    for c in _cases(data, "bilinear"):
        bl = interpolate.BilinearInterpolator(c["x"], c["y"], c["values"])
        q = np.array(c["query"])
        np.testing.assert_allclose(bl(q[:, 0], q[:, 1]), c["expected"], **kw)
    for c in _cases(data, "trilinear"):
        tl = interpolate.TrilinearInterpolator(c["x"], c["y"], c["z"], c["values"])
        q = np.array(c["query"])
        np.testing.assert_allclose(tl(q[:, 0], q[:, 1], q[:, 2]), c["expected"], **kw)


# ---------------------------------------------------------------- Requirement 13
_FUNCS = [
    math.exp,
    lambda t: t * math.sin(t),
    lambda t: 1.0 / (1.0 + t * t),
    lambda t: math.cos(3.0 * t) + t * t,
]


@pytest.mark.req("18.7")
def test_gauss_legendre_matches_hipparchus() -> None:
    data = load_reference("quad.json")
    rel = data["tolerance"]["gauss_rel"]
    for c in _cases(data, "gauss_legendre"):
        res = integrate.gauss_legendre(_FUNCS[c["function"]], c["a"], c["b"], c["n"])
        assert res.value == pytest.approx(c["value"], rel=rel, abs=1e-14), c["expression"]


@pytest.mark.req("18.7")
def test_converged_quadrature_matches_hipparchus() -> None:
    data = load_reference("quad.json")
    atol = data["tolerance"]["converged_abs"]
    for c in _cases(data, "converged"):
        f, a, b = _FUNCS[c["function"]], c["a"], c["b"]
        expr = c["expression"]
        assert integrate.trapezoid(f, a, b, 2**15).value == pytest.approx(
            c["trapezoid"], abs=atol
        ), expr
        assert integrate.simpson(f, a, b, 2**9).value == pytest.approx(c["simpson"], abs=atol), expr
        assert integrate.romberg(f, a, b).value == pytest.approx(c["romberg"], abs=atol), expr
        gk = integrate.adaptive_gauss_kronrod(f, a, b)
        assert gk.value == pytest.approx(c["romberg"], abs=atol), expr
        assert abs(gk.value - c["romberg"]) <= max(gk.error, atol), expr


# ---------------------------------------------------------------- Requirement 14
@pytest.mark.req("18.7")
def test_special_functions_match_hipparchus() -> None:
    data = load_reference("special.json")
    tol = data["tolerance"]
    kw = {"rtol": tol["rel"], "atol": tol["abs"]}
    one_arg: dict[str, Callable[[Any], Any]] = {
        "gamma": special.gamma,
        "gammaln": special.gammaln,
        "erf": special.erf,
        "erfc": special.erfc,
        "erfinv": special.erfinv,
        "ellipe": special.ellipe,
    }
    for kind, fn in one_arg.items():
        for c in _cases(data, kind):
            np.testing.assert_allclose(fn(np.array(c["x"])), c["expected"], err_msg=kind, **kw)
    for c in _cases(data, "ellipk"):
        # Hipparchus bigK is wrong for m < 0 (see "differences"), so compare 0 <= m < 1.
        m, e = np.array(c["x"]), np.array(c["expected"])
        ok = m >= 0.0
        assert ok.sum() >= 3
        np.testing.assert_allclose(special.ellipk(m[ok]), e[ok], err_msg="ellipk", **kw)
    for c in _cases(data, "betaln"):
        ab = np.array(c["ab"])
        np.testing.assert_allclose(special.betaln(ab[:, 0], ab[:, 1]), c["expected"], **kw)
    for c in _cases(data, "bessel_j"):
        vx = np.array(c["vx"])
        np.testing.assert_allclose(special.bessel_j(vx[:, 0], vx[:, 1]), c["expected"], **kw)
    for c in _cases(data, "legendre_p"):
        np.testing.assert_allclose(
            special.legendre_p(c["n"], np.array(c["x"])), c["expected"], **kw
        )
    two_arg: dict[str, Callable[[Any, Any], Any]] = {
        "ellipkinc": special.ellipkinc,
        "ellipeinc": special.ellipeinc,
    }
    for kind, fn2 in two_arg.items():
        for c in _cases(data, kind):
            pm = np.array(c["phi_m"])
            np.testing.assert_allclose(fn2(pm[:, 0], pm[:, 1]), c["expected"], err_msg=kind, **kw)
    for c in _cases(data, "ellipj"):
        um = np.array(c["u_m"])
        sn, cn, dn, _ = special.ellipj(um[:, 0], um[:, 1])
        np.testing.assert_allclose(np.stack([sn, cn, dn], axis=1), c["expected_sn_cn_dn"], **kw)
    carlson: dict[str, Callable[..., Any]] = {
        "carlson_rc": special.carlson_rc,
        "carlson_rd": special.carlson_rd,
        "carlson_rf": special.carlson_rf,
        "carlson_rg": special.carlson_rg,
        "carlson_rj": special.carlson_rj,
    }
    for kind, fn3 in carlson.items():
        for c in _cases(data, kind):
            args = np.array(c["args"])
            out = fn3(*(args[:, i] for i in range(args.shape[1])))
            np.testing.assert_allclose(out, c["expected"], err_msg=kind, **kw)
