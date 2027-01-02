# laskin

Flight-dynamics numerics for Python: derivatives, linear algebra, root finding and ODE solving, built on NumPy and SciPy.

Status: early development. Version 0.1.0 has derivatives, linear algebra, root finding and ODE solving with event handling. The API may change between releases. Requires Python 3.11 or newer.

## Install

```
pip install laskin
```

## What is in 0.1.0

- `laskin.diff`: `Gradient` and `Hessian` types that carry exact first and second derivatives through your own functions, plus `gradient`, `hessian`, `jacobian` and `variables`.
- `laskin.linalg`: `lu`, `qr`, `cholesky`, `svd`, `eigh`, `eig`, `schur`, `cond`, `expm`, `is_psd`, and `solve`, `inv` and `det`. The last three also accept `Gradient` and `Hessian` input.
- `laskin.roots`: `bisect`, `brent`, `bracketing_brent`, `secant`, `newton`, `polynomial_roots` and `find_bracket`.
- `laskin.ode`: `RungeKutta4`, `DormandPrince54` and `DormandPrince853` with dense output, events and derivatives through events.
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
## Development

Install the dependencies from `requirements.txt`, or use the `dev` extra:

```
pip install -e ".[dev]"
```

Run the checks with `pytest`, `ruff check .` and `mypy`.

### Hipparchus reference data

`tests/reference/data/*.json` holds results computed with Hipparchus 5.0 (linear algebra, derivatives,
root finding, ODEs and events). Each file records the Hipparchus version, algorithm, settings,
tolerance and explained differences. The tests in `tests/reference/` skip when a file is absent,
and the normal test suite does not need Java. To regenerate the data, run
`tests/reference/generator/run.sh` (Java 11 or newer; it downloads the Hipparchus jars on first use).

## Changelog

See `CHANGELOG.md`.

## License

Apache-2.0. See `LICENSE` and `NOTICE`.

## Benchmarks

`python benchmarks/bench_ode_vs_scipy.py` compares plain-input `DormandPrince853` with SciPy `DOP853` at equal tolerances (add `--profile` for a cProfile listing). `pytest benchmarks -s` reports the same ratios. Neither fails on speed, because timings on shared machines are noisy.
