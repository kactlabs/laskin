# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.4.1] - 2027-01-02

### Fixed

- `NOTICE` now attributes the DOP853 coefficients in `laskin.ode` to E. Hairer and G. Wanner and includes their BSD 2-clause license text. Version 0.4.0 did not ship this notice.

## [0.4.0] - 2027-01-02
### Added

- `laskin.cluster`: `kmeans` (k-means++ seeding), `fuzzy_kmeans`, `dbscan` and `distance_matrix`. Seeded by an explicit `numpy.random.Generator`. DBSCAN labels noise `-1` and accepts built-in or custom distances. A cluster count above the number of points raises `ValueError`.
- `laskin.fft`: `fft`, `ifft`, `rfft`, `irfft`, `dct`, `idct`, `dst` and `idst` wrapping `scipy.fft`, plus an own fast Walsh-Hadamard transform `hadamard` and `ihadamard`. All take `norm` (`"backward"`, `"ortho"` or `"forward"`) and a transform followed by its inverse with the same `norm` recovers the input. FFT, DCT and DST accept any length, and the Hadamard transform raises `DimensionError` unless the length is a power of two.

- `laskin.ode.GraggBulirschStoer`: adaptive extrapolation of the modified midpoint rule (Hairer, Norsett and Wanner, "Solving ODEs I", section II.9) with order and step selection, up to `max_rows` rows (order `2 * max_rows`). Dense output is a quintic Hermite polynomial through the start, the extrapolated middle and the end of each step, and steps are also limited by its accuracy when dense output or events are used.
- `laskin.ode.AdamsBashforth` and `laskin.ode.AdamsMoulton` (predictor-corrector, PECE) of order 1 to 12 (default 6), with coefficients computed exactly from their definition (same book, sections III.1 and III.2). They start, and restart after a state or derivative reset, with Dormand-Prince 8(5,3) steps, and re-sample the history by interpolation when the step changes.
- The new methods have the interface of `DormandPrince853`: forward and backward integration, scalar or per-component tolerances, `first_step`, `min_step`, `max_step`, `StepSizeError`, retries after non-finite steps, events with all four actions, `DenseSolution`, and `Gradient` and `Hessian` states with step control from values only by default. Events with a `Hessian` state raise `NotImplementedError`.
- `variables` has overloads, so `variables(x)` is typed as `Gradient` and `variables(x, 2)` as `Hessian`.
- `laskin.diff.Taylor`: Taylor coefficients of all monomials up to a chosen total order, in several variables. It supports the operations of `Gradient` and `Hessian` (arithmetic, powers, `sqrt`, `exp`, `log`, trigonometric, inverse trigonometric, hyperbolic, `arctan2`, `absolute`, `dot`, `cross`, `norm`, `concat`, `@`) and NumPy ufuncs. `Taylor.variables(x, order)` seeds any order, and `variables(x, order=3)` or higher returns a `Taylor`. `coefficient(alpha)`, `derivative(alpha)`, `deriv` and `second` read the results. Combining different variable counts or orders raises `DimensionError`, and mixing with `Gradient` or `Hessian` raises `TypeError`.
- Hipparchus 5.0 reference data for the v0.4 features (`fft.json`, `taylor.json`, `ode_multistep.json`, `cluster.json`), written by the new `tests/reference/generator/TransformReferenceGenerator.java` and checked by `tests/reference/test_hipparchus_v04.py`.
- `benchmarks/bench_kernels.py` and `benchmarks/test_bench_kernels.py` time the FFT, DCT, Hadamard, k-means, DBSCAN, Gragg-Bulirsch-Stoer, Adams and Taylor kernels. They report only and never fail on speed.
### Changed
- `tests/reference/generator/run.sh` also downloads the Hipparchus `clustering` and `fft` jars and runs the v0.4 generator.
### Known differences
- Hipparchus transforms powers of two only, and its DCT-I and DST-I carry a factor 1/2 relative to Laskin. Clustering is compared as a partition of well separated data because the random seeding differs. Adams and Gragg-Bulirsch-Stoer results are compared to solver accuracy, not to rounding.


## [0.3.0] - 2027-01-02

### Added

- `laskin.geometry.Rotation` with one documented convention: active rotations, scalar-first quaternions with `w >= 0`, `v' = R @ v`, and intrinsic Z-Y'-X'' Euler angles `(yaw, pitch, roll)`. Conversions to and from quaternion, matrix, axis-angle and Euler angles round-trip within 1e-12 rad away from gimbal lock.
- Euclidean geometry in `laskin.geometry`: `dot`, `cross`, `norm`, `normalize`, `project`, `angle_between`, `Line3D`, `Plane`, `Polygon2D`, `convex_hull`, `Circle` and `smallest_enclosing_circle`.
- `laskin.geometry.SphericalRegion`, a great-circle binary space partitioning tree: `polygon` (with holes), `cap`, `half_space`, `empty`, `full`, `union`, `intersection`, `difference`, `complement`, `contains`, `area`, `boundary_length` and `distance_to_boundary`. Regions may contain a pole, cross the ±180° meridian, have holes or exceed a hemisphere. A cap boundary is an inscribed polygon within a caller-set `max_error` of the circle, and an unmodified cap keeps its exact area and point test. Areas satisfy `area(A) + area(B) = area(A ∪ B) + area(A ∩ B)` within 1e-9 sr, including cuts that pass very close to a vertex.
- `laskin.interpolate` with `LinearInterpolator`, `CubicSplineInterpolator` (not-a-knot), `AkimaInterpolator`, `LagrangeInterpolator` (barycentric), `HermiteInterpolator` (any number of derivatives per sample), `BilinearInterpolator`, `BicubicInterpolator` and `TrilinearInterpolator`. Evaluation returns the stored sample exactly at a sample point, and a point outside the data raises `ValueError` unless `extrapolate=True`.
- `laskin.integrate` quadrature with error estimates: `trapezoid`, `simpson`, `romberg`, `gauss_legendre`, `adaptive_gauss_kronrod`, `lebedev_rule` and `lebedev_integrate`. Every rule returns a `QuadratureResult` (`value`, `error`, `evaluations`). `romberg` and `adaptive_gauss_kronrod` raise `ConvergenceError` carrying the best estimate when the tolerance is not met.
- Lebedev tables come from `scipy.integrate.lebedev_rule` (BSD-3-Clause, after R. Parrish's `getLebedevSphere`, also BSD-3-Clause), so the minimum SciPy version is now 1.15.
- `laskin.special` wrappers around `scipy.special`: `gamma`, `gammaln`, `beta`, `betaln`, `erf`, `erfc`, `erfinv`, `erfcinv`, `bessel_j/y/i/k`, `legendre_p`, `assoc_legendre_p`, Jacobi `ellipj`, Legendre elliptic integrals `ellipk`, `ellipe`, `ellipkinc`, `ellipeinc`, and Carlson `carlson_rc/rd/rf/rg/rj`. Inputs broadcast, scalars return floats, and a domain error, pole or overflow raises `ValueError` instead of returning NaN or infinity.
- Every elliptic function states its argument convention in its docstring: the Jacobi functions and Legendre integrals take the parameter `m = k**2`, not the modulus `k`, and Carlson forms take neither.
- `assoc_legendre_pnorm(n, m, x)`: fully normalized associated Legendre functions (geodesy convention, no Condon-Shortley phase), own code with a recurrence on normalized values. Finite and accurate to degree and order 360 and beyond; the sectoral seed is rescaled so it does not underflow near the poles.
- `gamma`, `gammaln`, `erf`, `erfc`, `erfinv`, `erfcinv`, `assoc_legendre_p` and `assoc_legendre_pnorm` accept `Gradient` and `Hessian` input (for the Legendre functions in `x`). A pole or overflow still raises `ValueError`. Derivatives of the Legendre functions at `x = ±1` are exact for order 0 and NaN for higher orders. Other special functions raise `TypeError` for derivative types.
- Sensor-coverage integration test in `tests/integration/test_sensor_coverage.py`. It checks the union area of five overlapping footprints (caps over the pole and across the ±180° meridian, and two polygons) against a seeded 400 000-point Monte Carlo estimate, within 4 standard errors.
- Hipparchus 5.0 reference data for rotations and spherical regions, interpolation, quadrature and special functions (`geometry.json`, `interp.json`, `quad.json`, `special.json`), written by the new `tests/reference/generator/GeometryReferenceGenerator.java`.

### Changed

- `scipy>=1.15` is now required, for the Lebedev tables.
- `tests/reference/generator/run.sh` also downloads the Hipparchus `geometry` jar and runs the v0.3 generator.

### Known differences

- Hipparchus `LegendreEllipticIntegral.bigK(m)` disagrees with Laskin for `m < 0`: Hipparchus gives `pi/4` at `m = -2`, while Laskin and mpmath give 1.17142. The reference test compares `ellipk` for `0 <= m < 1` only.
- Akima end slopes differ: SciPy extrapolates two extra slopes at each end, Hipparchus uses three-point differences. Akima is compared with Hipparchus on the interior intervals only.
- The cubic spline is not compared with Hipparchus, which uses natural end conditions (Laskin uses not-a-knot). The bicubic interpolator is not compared either, because Hipparchus estimates grid derivatives by finite differences. Hipparchus `HermiteInterpolator` is one global polynomial, so only two-node data is compared with Laskin's piecewise interpolator.

## [0.2.0] - 2027-01-01

### Added

- `laskin.fit` for batch estimation:
  - `linear_least_squares` solved by QR with column pivoting, with diagonal or full inverse-covariance weights, an optional Gaussian `Prior`, covariance and rank. A rank-deficient problem without a prior raises `SingularMatrixError` with the rank set.
  - `least_squares` with Levenberg-Marquardt (default) or Gauss-Newton. Jacobians come from automatic differentiation when none is given, including through an ODE propagation.
  - `polynomial_fit` and `harmonic_fit` (fixed frequencies).
  - Every fit returns a `FitResult` with solution, residuals, RMS, covariance, rank, iteration count and stop reason.
- `laskin.filter` with `LinearKalmanFilter`, `ExtendedKalmanFilter` and `UnscentedKalmanFilter`:
  - Joseph-form covariance updates for KF and EKF, and symmetric covariances after every step.
  - Innovation gating by probability. A rejected measurement is skipped and marked in `UpdateResult.accepted`.
  - Innovation, innovation covariance and normalized innovation squared for every update.
  - Automatic EKF Jacobians, including through a `laskin.ode` propagation.
  - Rauch-Tung-Striebel smoothing for KF and EKF with `smooth` and `rts_smooth`.
- `laskin.stats`:
  - Normal, uniform, exponential, lognormal, gamma, beta, Student t, chi-squared and F distributions.
  - `describe`, `covariance`, `correlation` and `linear_regression`.
  - t, chi-squared, F, Kolmogorov-Smirnov and Wilcoxon tests.
  - Streaming statistics with `running_stats`, `update_stats` and `merge_stats`.
  - `correlated_gaussian` and `gauss_markov`, which draw all random numbers from a caller-supplied `numpy.random.Generator`.
- `laskin.optimize.minimize` with Brent, Nelder-Mead, BFGS, SQP (SLSQP), linear programming and CMA-ES (own code). All methods return one `OptimizeResult`. Gradient methods use automatic gradients by default, and `success` requires that every constraint holds within `constraint_tol`.
- Orbit-determination integration test in `tests/integration/`. It recovers a two-body orbit from noisy ground-station ranges with batch least squares and with the EKF, and checks over a seeded 30-run Monte Carlo that the errors agree with the reported covariances (NEES, NIS and residual chi-squared).
- Hipparchus 5.0 reference data for least squares, Kalman filters and smoother, statistics and optimization (`lsq.json`, `filter.json`, `stats.json`, `optim.json`), written by the new `tests/reference/generator/OdReferenceGenerator.java`.

### Changed

- `tests/reference/generator/run.sh` also downloads the Hipparchus `stat`, `optim`, `filtering` and `fitting` jars and runs both generators. The v0.2 generator needs Java 16 or newer.

### Known differences

- The UKF builds sigma points from an eigendecomposition factor of the covariance, and Hipparchus uses the Cholesky factor. With a nonlinear measurement the corrected states differ from Hipparchus by about 1e-4 relative. The full-run comparison is kept as a strict expected failure (`test_unscented_filter_matches_hipparchus`). The owner decided to keep the eigendecomposition factor.
- `describe` returns the biased skewness and excess kurtosis. Hipparchus returns the unbiased estimators, so the reference test converts between them before comparing.

## [0.1.0] - 2027-01-01

### Added

- `laskin.roots` with `bisect`, `brent`, `bracketing_brent`, `secant`, `newton`, `polynomial_roots` and `find_bracket`. Bracketed methods can return the bracket end on either side of the root.
- `laskin.ode` with the `RungeKutta4`, `DormandPrince54` and `DormandPrince853` integrators, adaptive step control, `ODEResult` and `DenseSolution` dense output. Solutions can carry `Gradient` derivatives; `Hessian` states are supported without events.
- Event handling in `laskin.ode` through `Event`, `Action` and `EventRecord`:
  - Detection on the step interpolant with `max_check` sampling, a direction filter, and ordering of simultaneous events in registration order. An event function that is zero at the start is not reported.
  - The actions `CONTINUE`, `STOP`, `RESET_STATE` and `RESET_DERIVATIVES`, with restarts that do not re-trigger the same crossing. `Event` rejects a `reset` function for any action other than `RESET_STATE`.
  - Dense output cut at events, with `side="before"` and `side="after"` at a reset time.
  - Derivatives through events for `Gradient` states and all four actions, including the event-time derivative in `EventRecord.t_derivative` and `ODEResult.t_derivative`.
- Bouncing-ball tests and Hypothesis property tests for event detection and for derivatives through resets.

### Fixed

- `EventDetector.restart` no longer misses the next crossing when the event function is exactly zero at the restart point, such as a ball reset at height 0.

### Known limitations

- After a reset or stop, simultaneous events registered later are dropped.
- Events with `Hessian` states raise `NotImplementedError`.
- With a `Gradient` state, the event function, reset and right-hand side must accept a `Gradient` time, using NumPy ufuncs on `t`.
- A `ConvergenceError` is raised when the event function has zero slope at the crossing, to working precision.

## [0.0.2] - 2027-01-01

First release with functional code. It replaces the empty 0.0.1 placeholder. The API is not stable yet.

### Added

- Package skeleton with `src/laskin/` layout, Apache-2.0 license, and a `py.typed` marker.
- `laskin.errors` with `LaskinError`, `DimensionError`, `ConvergenceError`, `SingularMatrixError`, `BracketError` and `StepSizeError`.
- `laskin.diff` with the `Gradient` and `Hessian` types and the `gradient`, `hessian`, `jacobian` and `variables` functions.
- Derivative-aware elementary functions at package level, such as `sin`, `exp`, `sqrt`, `arctan2`, `dot`, `cross` and `norm`.
- `laskin.linalg` with `lu`, `qr`, `cholesky`, `svd`, `eigh`, `eig`, `schur`, `cond`, `expm` and `is_psd`. SciPy failures are converted to Laskin errors, and `cholesky` raises `SingularMatrixError` on a matrix that is not positive definite.
- `laskin.linalg.solve`, `inv` and `det` for plain arrays, `Gradient` and `Hessian`. The value matrix is factorized once and reused for the derivatives.
- Unit tests and Hypothesis property tests, with a 90% coverage gate, and a CI workflow for Linux, macOS and Windows on Python 3.11 to 3.13.

### Notes

- The `laskin.roots` and `laskin.ode` subpackages are empty in this release.

[Unreleased]: https://github.com/kactlabs/laskin/compare/v0.4.1...HEAD
[0.4.1]: https://github.com/kactlabs/laskin/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/kactlabs/laskin/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/kactlabs/laskin/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/kactlabs/laskin/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/kactlabs/laskin/compare/v0.0.2...v0.1.0
[0.0.2]: https://github.com/kactlabs/laskin/releases/tag/v0.0.2
