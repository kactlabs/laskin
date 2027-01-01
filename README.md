# laskin

Flight-dynamics numerics for Python: derivatives, linear algebra, root finding and ODE solving, built on NumPy and SciPy.

Status: early development. Version 0.0.2 has derivatives and linear algebra. Root finding and ODE solving are not implemented yet. The API may change between releases. Requires Python 3.11 or newer.

## Install

```
pip install laskin
```

## What is in 0.0.2

- `laskin.diff`: `Gradient` and `Hessian` types that carry exact first and second derivatives through your own functions, plus `gradient`, `hessian`, `jacobian` and `variables`.
- `laskin.linalg`: `lu`, `qr`, `cholesky`, `svd`, `eigh`, `eig`, `schur`, `cond`, `expm`, `is_psd`, and `solve`, `inv` and `det`. The last three also accept `Gradient` and `Hessian` input.
- `laskin.errors`: `LaskinError` and its subclasses. Failures raise these errors, and results are never silently NaN.

## Example

```python
import numpy as np
from laskin import linalg

a = np.array([[4.0, 1.0], [2.0, 3.0]])
b = np.array([1.0, 2.0])
x = linalg.solve(a, b)
```

A singular matrix raises `SingularMatrixError`.

## Development

Install the dependencies from `requirements.txt`, or use the `dev` extra:

```
pip install -e ".[dev]"
```

Run the checks with `pytest`, `ruff check .` and `mypy`.

## Changelog

See `CHANGELOG.md`.

## License

Apache-2.0. See `LICENSE` and `NOTICE`.
