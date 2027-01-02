# laskin

Flight-dynamics numerics for Python: derivatives, linear algebra, root finding, ODE solving, least squares, Kalman filters, statistics, optimization, geometry on the sphere, interpolation, quadrature and special functions, built on NumPy and SciPy.

Status: early development. Version 0.4.1 adds FFT and related transforms, clustering, arbitrary-order Taylor derivatives and the Gragg-Bulirsch-Stoer and Adams ODE methods to the 0.1.0 flight core, the 0.2.0 orbit-determination tools and the 0.3.0 geometry, interpolation, quadrature and special functions. The API may change between releases. Requires Python 3.11 or newer.

## Install

```
pip install laskin
```

## What is in 0.4.1

- `laskin.diff`: `Gradient`, `Hessian` and `Taylor` types that carry exact first, second and arbitrary-order derivatives through your own functions, plus `gradient`, `hessian`, `jacobian` and `variables`.
- `laskin.linalg`: `lu`, `qr`, `cholesky`, `svd`, `eigh`, `eig`, `schur`, `cond`, `expm`, `is_psd`, and `solve`, `inv` and `det`. The last three also accept `Gradient` and `Hessian` input.
- `laskin.roots`: `bisect`, `brent`, `bracketing_brent`, `secant`, `newton`, `polynomial_roots` and `find_bracket`.
- `laskin.ode`: `RungeKutta4`, `DormandPrince54`, `DormandPrince853`, `GraggBulirschStoer` (extrapolation) and the multistep `AdamsBashforth` and `AdamsMoulton` (predictor-corrector), all with dense output, events and derivatives through events. The Adams methods control the local error per step, and they take many more steps than DP8(5,3), so their global error is a larger multiple of the tolerance.
- `laskin.fit`: `linear_least_squares` (pivoted QR, weights, prior, covariance, rank check), `least_squares` (Levenberg-Marquardt or Gauss-Newton, with automatic Jacobians), `polynomial_fit` and `harmonic_fit`.
- `laskin.filter`: `LinearKalmanFilter`, `ExtendedKalmanFilter` and `UnscentedKalmanFilter` with process noise, innovation gating and innovation outputs, plus Rauch-Tung-Striebel smoothing with `smooth`. The EKF computes Jacobians automatically, also through a `laskin.ode` propagation.
- `laskin.stats`: common distributions, descriptive and streaming statistics, covariance, correlation, linear regression, t, chi-squared, F, Kolmogorov-Smirnov and Wilcoxon tests, correlated Gaussian vectors and Gauss-Markov processes. Random draws take a `numpy.random.Generator`, so a seed gives a repeatable sequence.
- `laskin.optimize`: `minimize` with Brent, Nelder-Mead, BFGS, SQP, linear programming and CMA-ES, all returning one `OptimizeResult`.
- `laskin.geometry`: `Rotation` (quaternion, matrix, axis-angle and Z-Y'-X'' Euler angles, one active scalar-first convention), vectors, lines, planes, 2-D polygons, convex hull and smallest enclosing circle, and `SphericalRegion` for caps and great-circle polygons on the unit sphere with union, intersection, difference, complement, area, boundary length, point test and distance to boundary.
- `laskin.interpolate`: linear, cubic spline, Akima, Lagrange, Hermite with any number of derivatives, bilinear, bicubic and trilinear interpolators. Points outside the data raise `ValueError` unless `extrapolate=True`.
- `laskin.integrate`: trapezoid, Simpson, Romberg, Gauss-Legendre, adaptive Gauss-Kronrod and Lebedev rules on the sphere, each returning a value and an error estimate.
- `laskin.special`: gamma, beta, error functions, Bessel functions, Legendre and fully normalized associated Legendre functions (stable to degree and order 360), Jacobi elliptic functions, and Legendre and Carlson elliptic integrals. Elliptic functions take the parameter `m = k**2`. Gamma, the error functions and the associated Legendre functions accept `Gradient` and `Hessian`.
- `laskin.fft`: complex and real FFT with inverses, DCT and DST (types 1 to 4) wrapping `scipy.fft`, and an own fast Hadamard transform. Each takes `norm="backward" | "ortho" | "forward"`. FFT accepts any length, and the Hadamard transform raises `DimensionError` unless the length is a power of two.
- `laskin.cluster`: k-means with k-means++ seeding, fuzzy k-means and DBSCAN on NumPy, with `scipy.spatial` for neighbour searches and distances. `kmeans` and `fuzzy_kmeans` take a `numpy.random.Generator`, so a seed gives the same clusters. `dbscan` labels noise `-1` and is the only function that takes a custom distance callable. Asking for more clusters than points raises `ValueError`.
- `laskin.errors`: `LaskinError` and its subclasses. Failures raise these errors, and results are never silently NaN.

## Quick start
All quantities are SI (metres, seconds, radians).
```python
import numpy as np
from laskin import linalg, roots

x = linalg.solve(np.array([[4.0, 1.0], [2.0, 3.0]]), np.array([1.0, 2.0]))
root = roots.brent(lambda t: np.cos(t) - t, 0.0, 1.0).x
```
A singular matrix raises `SingularMatrixError`. Every public function has a docstring with units, shapes, the errors it raises, an example and a source reference.
## Example: next perigee with derivatives
This integrates a two-body orbit until the next perigee and returns the perigee time, the state there and its 6x6 sensitivity to the initial state. The runnable script is `examples/perigee.py`, and CI runs it.
```python
import numpy as np
import laskin as lk
from laskin.ode import Action, DormandPrince853, Event

MU = 3.986004418e14  # m^3/s^2

def two_body(t, y):
    r, v = y[:3], y[3:]
    return lk.concat([v, -MU * r / lk.norm(r) ** 3])

perigee = Event(
    function=lambda t, y: lk.dot(y[:3], y[3:]),
    direction="increasing",
    action=Action.STOP,
    name="perigee",
)

y0 = np.array([7.0e6, 0.0, 0.0, 0.0, 8.0e3, 0.0])  # starts at perigee
solver = DormandPrince853(rtol=1e-12, atol=[1e-6] * 3 + [1e-9] * 3)
result = solver.solve(
    two_body, (0.0, 20_000.0), lk.diff.variables(y0), events=[perigee], dense=True
)

result.t                  # time of the next perigee, with derivatives
result.y.jacobian         # 6x6 sensitivity of the perigee state
result.sol(1000.0).value  # state at t = 1000 s
```
## Example: orbit determination from ranges

Batch least squares differentiates the residuals automatically, through the ODE propagation. This is a shortened version of `tests/integration/test_orbit_determination.py`, which also runs the EKF and checks the errors against the reported covariances over a seeded Monte Carlo.

```python
import numpy as np
import laskin as lk
from laskin import fit
from laskin.ode import DormandPrince853

MU = 3.986004418e14  # m^3/s^2
solver = DormandPrince853(rtol=1e-12, atol=[1e-6] * 3 + [1e-9] * 3)
stations = np.array([[6.4e6, 0.0, 0.0], [0.0, 6.4e6, 0.0], [0.0, 0.0, 6.4e6]])  # m, inertial
times = np.arange(60.0, 3001.0, 60.0)  # s

def two_body(t, y):
    return lk.concat([y[3:], -MU * y[:3] / lk.norm(y[:3]) ** 3])

def predicted_ranges(x0):
    sol = solver.solve(two_body, (0.0, times[-1]), x0, dense=True).sol
    return lk.concat([lk.norm(sol(t)[:3] - s).reshape(1) for t in times for s in stations])

truth = np.array([6.93e6, 0.0, 0.0, 0.0, 4.69e3, 5.92e3])
rng = np.random.default_rng(1)
z = np.asarray(predicted_ranges(truth)) + 10.0 * rng.standard_normal(times.size * 3)

guess = truth + np.array([100.0, -80.0, 50.0, 0.1, -0.05, 0.08])
res = fit.least_squares(
    lambda x: z - predicted_ranges(x), guess, weights=np.full(z.size, 1.0 / 10.0**2)
)
res.x, res.covariance, res.rms  # estimate, its 6x6 covariance, residual RMS (m)
```

## Example: sensor coverage on the sphere

Footprints combine with set operations, and `area` is in steradians. `tests/integration/test_sensor_coverage.py` checks a five-footprint union against a seeded Monte Carlo estimate.

```python
import numpy as np
from laskin.geometry import SphericalRegion

def unit(lon_deg, lat_deg):
    lon, lat = np.radians([lon_deg, lat_deg])
    return np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])

polar = SphericalRegion.cap(unit(0, 90), np.radians(25), max_error=1e-4)
seam = SphericalRegion.cap(unit(180, 55), np.radians(20), max_error=1e-4)  # crosses 180 deg
swath = SphericalRegion.polygon([unit(160, 20), unit(-160, 20), unit(-160, 45), unit(160, 45)])

coverage = polar.union(seam).union(swath)
coverage.area                      # sr
coverage.contains(unit(179, 40))   # True
```

## Development

Install the dependencies from `requirements.txt`, or use the `dev` extra:

```
pip install -e ".[dev]"
```

Run the checks with `pytest`, `ruff check .` and `mypy`.

### Hipparchus reference data

`tests/reference/data/*.json` holds results computed with Hipparchus 5.0: linear algebra, derivatives,
root finding, ODEs and events (v0.1), least squares and curve fitting, Kalman filters and
smoother, statistics and optimization (v0.2), and rotations, spherical regions, interpolation,
quadrature and special functions (v0.3), and FFT and related transforms, Taylor derivatives, the Gragg-Bulirsch-Stoer and Adams methods and clustering (v0.4). Each file records the Hipparchus version, algorithm,
settings, tolerance and explained differences. The tests in `tests/reference/` skip when a file is
absent, and the normal test suite does not need Java. To regenerate the data, run
`tests/reference/generator/run.sh` (Java 16 or newer; it downloads the Hipparchus jars on first use).

Known difference: the full unscented-filter comparison is an expected failure. Laskin builds sigma
points from an eigendecomposition factor and Hipparchus from the Cholesky factor, so with a
nonlinear measurement the results differ by about 1e-4 relative. This is accepted and kept on purpose;
the strict expected-failure test `test_unscented_filter_matches_hipparchus` documents it.

Known differences in the v0.3 data, each recorded in the JSON file: Hipparchus
`LegendreEllipticIntegral.bigK(m)` is wrong for `m < 0` (it gives `pi/4` at `m = -2`; Laskin and
mpmath give 1.17142), so `ellipk` is compared for `0 <= m < 1` only. Akima end slopes differ between
SciPy and Hipparchus, so Akima is compared on interior intervals only. The cubic spline (natural in
Hipparchus, not-a-knot in Laskin) and the bicubic interpolator (finite-difference derivatives in
Hipparchus) are not compared.
Known differences in the v0.4 data, each recorded in the JSON file: Hipparchus transforms only
powers of two (DCT-I: 2^k + 1), so only those lengths are compared, and its DCT-I and DST-I carry a
factor 1/2 relative to Laskin. The Adams and Gragg-Bulirsch-Stoer methods pick steps and orders
differently, so final states agree to solver accuracy (case tolerances are in `ode_multistep.json`).
Hipparchus clustering seeds randomly, so k-means, fuzzy k-means and DBSCAN are compared as
partitions of well separated data, not label by label.

## Changelog

See `CHANGELOG.md`.

## License

Apache-2.0. See `LICENSE` and `NOTICE`.

## Benchmarks

`python benchmarks/bench_ode_vs_scipy.py` compares plain-input `DormandPrince853` with SciPy `DOP853` at equal tolerances (add `--profile` for a cProfile listing). `pytest benchmarks -s` reports the same ratios. Neither fails on speed, because timings on shared machines are noisy. `python benchmarks/bench_kernels.py` times the v0.4 kernels (FFT, DCT, Hadamard, k-means, fuzzy k-means, DBSCAN, Gragg-Bulirsch-Stoer, Adams, Taylor) and shows the ratio to SciPy or `DormandPrince853` where one exists; run it with `PYTHONPATH=src` if the package is not installed.
