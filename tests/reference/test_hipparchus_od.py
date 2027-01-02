"""Agreement with Hipparchus 5.0 for Requirements 7 to 10 (least squares, filters, statistics,
optimization), Requirements 18.7 and 18.8.

Each test loads a JSON file written by ``tests/reference/generator`` and compares within the
tolerance stored in that file. Tests skip when the file is absent.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import laskin as lk
from laskin import fit, optimize, stats
from laskin.filter import (
    ExtendedKalmanFilter,
    GaussianState,
    LinearKalmanFilter,
    Measurement,
    UnscentedKalmanFilter,
    smooth,
)

from .conftest import load_reference

Array = np.ndarray[Any, Any]


def _close(actual: Any, expected: Any, tol: dict[str, float], what: str = "") -> None:
    np.testing.assert_allclose(
        actual, expected, rtol=tol.get("rel", 0.0), atol=tol.get("abs", 0.0), err_msg=what
    )


# ---------------------------------------------------------------- Requirement 7


@pytest.mark.req("18.7")
def test_least_squares_matches_hipparchus() -> None:
    data = load_reference("lsq.json")
    tol = data["tolerance"]
    for case in data["cases"]:
        kind = case["kind"]
        if kind == "linear":
            a, b = np.array(case["a"]), np.array(case["b"])
            res = fit.linear_least_squares(a, b, weights=case["weights"])
            _close(res.x, case["x"], tol["linear"], "linear x")
            _close(res.covariance, case["covariance"], {"rel": tol["covariance_rel"]}, "cov")
            assert res.rms == pytest.approx(case["rms_unweighted"], rel=1e-9)
        elif kind == "nonlinear":
            t, y = np.array(case["t"]), np.array(case["y"])

            def residual(p: Any, t: Array = t, y: Array = y) -> Any:
                return y - (p[0] * lk.exp(p[1] * t) + p[2])

            res = fit.least_squares(
                residual, case["x0"], method=case["method"], tol=1e-13, max_iterations=500
            )
            _close(res.x, case["x"], tol["nonlinear"], f"nonlinear {case['method']}")
            _close(res.covariance, case["covariance"], {"rel": tol["covariance_rel"]}, "cov")
            assert res.rms == pytest.approx(case["rms_unweighted"], rel=1e-6)
        elif kind == "polynomial":
            res = fit.polynomial_fit(case["t"], case["y"], case["degree"], weights=case["weights"])
            _close(res.x, case["coefficients"], tol["polynomial"], "polynomial")
        else:
            res = fit.harmonic_fit(case["t"], case["y"], [case["omega"]], constant=False)
            cos_part, sin_part = res.x
            amplitude = float(np.hypot(cos_part, sin_part))
            phase = float(np.arctan2(-sin_part, cos_part))
            assert amplitude == pytest.approx(case["amplitude"], abs=tol["harmonic"]["abs"])
            assert phase == pytest.approx(case["phase"], abs=tol["harmonic"]["abs"])


# ---------------------------------------------------------------- Requirement 8


def _assert_step(
    predicted: GaussianState,
    corrected: GaussianState,
    s_matrix: Any,
    ref: dict[str, Any],
    tol: dict[str, float],
    label: str,
) -> None:
    _close(predicted.mean, ref["predicted_state"], tol, f"{label} predicted state")
    _close(predicted.covariance, ref["predicted_covariance"], tol, f"{label} predicted cov")
    _close(corrected.mean, ref["state"], tol, f"{label} state")
    _close(corrected.covariance, ref["covariance"], tol, f"{label} cov")
    if "innovation_covariance" in ref and s_matrix is not None:
        _close(s_matrix, ref["innovation_covariance"], tol, f"{label} innovation cov")


def _run_filter(
    flt: Any, case: dict[str, Any], model: Any, jac: Any, tol: dict[str, float], label: str
) -> list[GaussianState]:
    state = GaussianState(0.0, np.array(case["x0"]), np.array(case["p0"]))
    filtered = [state]
    r = np.atleast_2d(np.array(case["r"], dtype=float))
    for i, (t, ref) in enumerate(zip(case["times"], case["steps"], strict=True)):
        predicted = flt.predict(state, t)
        z = np.atleast_1d(np.array(case["z"][i], dtype=float))
        meas = Measurement(t, z, r, model, jac)
        result = flt.update(predicted, meas)
        assert result.accepted
        _assert_step(predicted, result.state, result.innovation_covariance, ref, tol, label)
        state = result.state
        filtered.append(state)
    return filtered


def _cv_matrices(dt: float, q: float) -> tuple[Array, Array]:
    f = np.array([[1.0, dt], [0.0, 1.0]])
    qm = q * np.array([[dt**3 / 3.0, dt**2 / 2.0], [dt**2 / 2.0, dt]])
    return f, qm


def _planar_matrices(dt: float, q: float) -> tuple[Array, Array]:
    f = np.eye(4)
    f[0, 2] = f[1, 3] = dt
    a, b, c = q * dt**3 / 3.0, q * dt**2 / 2.0, q * dt
    qm = np.array([[a, 0, b, 0], [0, a, 0, b], [b, 0, c, 0], [0, b, 0, c]])
    return f, qm


def _range_bearing(x: Any) -> Any:
    distance = lk.sqrt(x[0] * x[0] + x[1] * x[1]).reshape(1)
    return lk.concat([distance, lk.atan2(x[1], x[0]).reshape(1)])


def _case(data: dict[str, Any], kind: str, index: int = 0) -> dict[str, Any]:
    found = [c for c in data["cases"] if c["kind"] == kind]
    return dict(found[index])


@pytest.mark.req("18.7")
def test_linear_filter_and_smoother_match_hipparchus() -> None:
    data = load_reference("filter.json")
    tol = data["tolerance"]["kf"]
    case = _case(data, "kf")
    h = np.array([[1.0, 0.0]])

    def transition(t0: float, t1: float) -> Array:
        return _cv_matrices(t1 - t0, case["q"])[0]

    def process_noise(t0: float, t1: float) -> Array:
        return _cv_matrices(t1 - t0, case["q"])[1]

    flt = LinearKalmanFilter(transition, process_noise)
    filtered = _run_filter(flt, {**case, "z": [[v] for v in case["z"]]}, h, None, tol, "kf")
    smoothed = smooth(flt, filtered).states
    assert len(smoothed) == len(case["smoothed"])
    stol = data["tolerance"]["smoother"]
    for got, ref in zip(smoothed, case["smoothed"], strict=True):
        assert got.t == pytest.approx(ref["t"])
        _close(got.mean, ref["state"], stol, "smoothed state")
        _close(got.covariance, ref["covariance"], stol, "smoothed covariance")


@pytest.mark.req("18.7")
def test_extended_filter_and_smoother_match_hipparchus() -> None:
    data = load_reference("filter.json")
    case = _case(data, "ekf")

    def transition(t0: float, x: Any, t1: float) -> Any:
        f = _planar_matrices(t1 - t0, case["q"])[0]
        return f @ x

    def process_noise(t0: float, t1: float) -> Array:
        return _planar_matrices(t1 - t0, case["q"])[1]

    flt = ExtendedKalmanFilter(transition, process_noise)
    filtered = _run_filter(flt, case, _range_bearing, None, data["tolerance"]["ekf"], "ekf")
    smoothed = smooth(flt, filtered).states
    assert len(smoothed) == len(case["smoothed"])
    stol = data["tolerance"]["smoother"]
    for got, ref in zip(smoothed, case["smoothed"], strict=True):
        _close(got.mean, ref["state"], stol, "smoothed state")
        _close(got.covariance, ref["covariance"], stol, "smoothed covariance")


def _ukf_setup(case: dict[str, Any]) -> tuple[UnscentedKalmanFilter, Any]:
    def transition(t0: float, x: Array, t1: float) -> Array:
        return _planar_matrices(t1 - t0, case["q"])[0] @ x

    def process_noise(t0: float, t1: float) -> Array:
        return _planar_matrices(t1 - t0, case["q"])[1]

    def model(x: Any) -> Any:
        x = np.asarray(x)
        return np.array([np.hypot(x[0], x[1]), np.arctan2(x[1], x[0])])

    flt = UnscentedKalmanFilter(
        transition, process_noise, alpha=case["alpha"], beta=case["beta"], kappa=case["kappa"]
    )
    return flt, model


@pytest.mark.req("18.7")
@pytest.mark.parametrize("index", [0, 1])
def test_unscented_first_prediction_matches_hipparchus(index: int) -> None:
    # With a linear transition the predicted mean and covariance do not depend on the
    # choice of covariance square root, so this part uses the same algorithm.
    data = load_reference("filter.json")
    case = _case(data, "ukf", index)
    flt, _ = _ukf_setup(case)
    state = GaussianState(0.0, np.array(case["x0"]), np.array(case["p0"]))
    predicted = flt.predict(state, case["times"][0])
    tol = data["tolerance"]["ukf"]
    _close(predicted.mean, case["steps"][0]["predicted_state"], tol, "ukf predicted state")
    _close(predicted.covariance, case["steps"][0]["predicted_covariance"], tol, "ukf predicted cov")


@pytest.mark.req("18.7")
@pytest.mark.xfail(
    strict=True,
    reason="Hipparchus draws sigma points from the Cholesky factor, Laskin from an "
    "eigendecomposition factor; with a nonlinear measurement the corrected states differ "
    "by about 1e-4 relative. Known difference, accepted by the owner "
    "(see filter.json differences, README and CHANGELOG).",
)
@pytest.mark.parametrize("index", [0, 1])
def test_unscented_filter_matches_hipparchus(index: int) -> None:
    data = load_reference("filter.json")
    case = _case(data, "ukf", index)
    flt, model = _ukf_setup(case)
    _run_filter(flt, case, model, None, data["tolerance"]["ukf"], "ukf")


# ---------------------------------------------------------------- Requirement 9

_DISTRIBUTIONS: dict[str, Callable[..., stats.Distribution]] = {
    "normal": stats.normal,
    "uniform": stats.uniform,
    "exponential": stats.exponential,
    "lognormal": stats.lognormal,
    "gamma": stats.gamma,
    "beta": stats.beta,
    "student_t": stats.student_t,
    "chi_squared": stats.chi_squared,
    "f_distribution": stats.f_distribution,
}


@pytest.mark.req("18.7")
def test_distributions_match_hipparchus() -> None:
    data = load_reference("stats.json")
    tol = data["tolerance"]
    for case in data["cases"]:
        if case["kind"] != "distribution":
            continue
        dist = _DISTRIBUTIONS[case["name"]](*case["params"])
        label = case["name"]
        _close(dist.pdf(case["x"]), case["pdf"], tol["pdf_cdf"], f"{label} pdf")
        _close(dist.cdf(case["x"]), case["cdf"], tol["pdf_cdf"], f"{label} cdf")
        _close(dist.ppf(case["p"]), case["ppf"], tol["ppf"], f"{label} ppf")
        _close(dist.mean, case["mean"], tol["moments"], f"{label} mean")
        _close(dist.variance, case["variance"], tol["moments"], f"{label} variance")


@pytest.mark.req("18.7")
def test_descriptive_statistics_match_hipparchus() -> None:
    data = load_reference("stats.json")
    tol = data["tolerance"]
    desc = _case(data, "describe")
    d = stats.describe(desc["x"])
    n = d.n
    assert n == desc["n"]
    _close(d.mean, desc["mean"], tol["moments"], "mean")
    _close(d.variance, desc["variance"], tol["moments"], "variance")
    _close(d.std, desc["std"], tol["moments"], "std")
    assert d.minimum == desc["min"] and d.maximum == desc["max"]
    # Hipparchus reports the unbiased skewness G1 and excess kurtosis G2; Laskin the biased g1, g2.
    g1 = n**0.5 * (n - 1) ** 0.5 / (n - 2) * d.skewness
    g2 = (n - 1) / ((n - 2) * (n - 3)) * ((n + 1) * d.kurtosis + 6.0)
    _close(g1, desc["skewness"], tol["moments"], "skewness")
    _close(g2, desc["kurtosis"], tol["moments"], "kurtosis")

    cov = _case(data, "covariance")
    data_matrix = np.array(cov["data"])
    _close(stats.covariance(data_matrix), cov["covariance"], tol["tests"], "covariance")
    _close(stats.correlation(data_matrix), cov["correlation"], tol["tests"], "correlation")
    reg = stats.linear_regression(data_matrix[:, 0], data_matrix[:, 1])
    for key, got in (
        ("slope", reg.slope),
        ("intercept", reg.intercept),
        ("rvalue", reg.rvalue),
        ("pvalue", reg.pvalue),
        ("slope_stderr", reg.slope_stderr),
        ("intercept_stderr", reg.intercept_stderr),
    ):
        _close(got, cov[key], tol["tests"], key)

    stream = _case(data, "streaming")
    merged = stats.merge_stats(
        stats.running_stats(stream["chunk1"]), stats.running_stats(stream["chunk2"])
    )
    assert merged.n == stream["n"]
    _close(merged.mean, stream["mean"], tol["moments"], "streaming mean")
    _close(merged.variance, stream["variance"], tol["moments"], "streaming variance")


@pytest.mark.req("18.7")
def test_hypothesis_tests_match_hipparchus() -> None:
    data = load_reference("stats.json")
    tol = data["tolerance"]["tests"]
    t = _case(data, "t_test")
    for key, res in (
        ("one_sample", stats.t_test(t["x"], popmean=t["popmean"])),
        ("welch", stats.t_test(t["x"], t["y"], equal_var=False)),
        ("pooled", stats.t_test(t["x"], t["y"], equal_var=True)),
        ("paired", stats.t_test(t["paired_x"], t["y"], paired=True)),
    ):
        _close(res.statistic, t[key]["statistic"], tol, f"t {key} statistic")
        _close(res.pvalue, t[key]["pvalue"], tol, f"t {key} pvalue")

    c = _case(data, "chi_squared_test")
    res = stats.chi_squared_test(c["observed"], c["expected"])
    _close(res.statistic, c["statistic"], tol, "chi2 statistic")
    _close(res.pvalue, c["pvalue"], tol, "chi2 pvalue")
    assert res.df == c["df"]

    k = _case(data, "ks_test")
    one = stats.ks_test(k["x"], stats.normal(*k["normal"]))
    two = stats.ks_test(k["x"], k["y"])
    _close(one.statistic, k["one_sample"]["statistic"], tol, "ks one statistic")
    _close(one.pvalue, k["one_sample"]["pvalue"], tol, "ks one pvalue")
    _close(two.statistic, k["two_sample"]["statistic"], tol, "ks two statistic")
    _close(two.pvalue, k["two_sample"]["pvalue"], tol, "ks two pvalue")

    w = _case(data, "wilcoxon_test")
    res = stats.wilcoxon_test(w["x"], w["y"])
    n = len(w["x"])
    total = n * (n + 1) / 2.0
    assert w["statistic_hipparchus"] in (res.statistic, total - res.statistic)
    _close(res.pvalue, w["pvalue_exact"], tol, "wilcoxon pvalue")


# ---------------------------------------------------------------- Requirement 10


@pytest.mark.req("18.7")
def test_optimizers_match_hipparchus() -> None:
    data = load_reference("optim.json")
    tol = data["tolerance"]
    by_name = {c["name"]: c for c in data["cases"]}

    ref = by_name["brent"]
    res = optimize.minimize(lambda p: p[0] ** 4 - 3.0 * p[0] + 1.0, ref["bracket"], method="brent")
    assert res.success
    _close(res.x, ref["x"], tol["brent"], "brent x")
    _close(res.fun, ref["fun"], {"abs": 1e-10}, "brent fun")

    def nm_fun(p: Any) -> Any:
        return lk.exp(p[0]) - 2.0 * p[0] + (p[1] - p[0]) ** 2

    ref = by_name["nelder-mead"]
    res = optimize.minimize(nm_fun, ref["x0"], method="nelder-mead", tol=1e-12, max_iterations=5000)
    assert res.success
    _close(res.x, ref["x"], tol["nelder_mead"], "nelder-mead x")

    def smooth_fun(p: Any) -> Any:
        return (p[0] - 1.0) ** 2 + 2.0 * (p[1] + 2.0) ** 2 + p[0] * p[1]

    ref = by_name["conjugate-gradient"]
    res = optimize.minimize(smooth_fun, ref["x0"], method="bfgs", tol=1e-10)
    assert res.success
    _close(res.x, ref["x"], tol["conjugate_gradient"], "bfgs x")

    ref = by_name["sqp"]
    p_mat, q_vec = np.array(ref["p"]), np.array(ref["q"])

    def quad(x: Any) -> Any:
        return 0.5 * (x @ (p_mat @ x)) + q_vec @ x

    a_eq = np.array(ref["eq"]["a"])
    a_in = np.array(ref["ineq"]["a"])
    cons = [
        optimize.Constraint(lambda x: a_eq @ x - np.array(ref["eq"]["b"]), "eq"),
        optimize.Constraint(lambda x: a_in @ x - np.array(ref["ineq"]["lower"]), "ineq"),
    ]
    res = optimize.minimize(quad, ref["x0"], method="sqp", constraints=cons, tol=1e-12)
    assert res.success
    _close(res.x, ref["x"], tol["sqp"], "sqp x")
    _close(res.fun, ref["fun"], tol["sqp"], "sqp fun")

    ref = by_name["linprog"]
    res = optimize.minimize(
        np.array(ref["c"]),
        method="linprog",
        a_ub=ref["a_ub"],
        b_ub=ref["b_ub"],
        bounds=(0.0, np.inf),
    )
    assert res.success
    _close(res.x, ref["x"], tol["linprog"], "linprog x")
    _close(res.fun, ref["fun"], tol["linprog"], "linprog fun")

    ref = by_name["cma-es"]

    def cma_fun(p: Any) -> float:
        s = sum((float(p[i]) - (i + 1)) ** 2 for i in range(3))
        return s + 0.1 * float(p[0]) * float(p[1])

    res = optimize.minimize(
        cma_fun,
        ref["x0"],
        method="cma-es",
        bounds=(-5.0, 5.0),
        rng=np.random.default_rng(20240607),
        sigma0=ref["sigma"],
        tol=1e-12,
        max_iterations=5000,
    )
    assert res.success
    _close(res.x, ref["x"], tol["cma_es"], "cma-es x")
