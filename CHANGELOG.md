# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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

[Unreleased]: https://github.com/kactlabs/laskin/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/kactlabs/laskin/compare/v0.0.2...v0.1.0
[0.0.2]: https://github.com/kactlabs/laskin/releases/tag/v0.0.2
