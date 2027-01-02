"""Time and state of the next perigee, with derivatives, for a two-body orbit.

All quantities are SI (m, s, rad). Run with ``python examples/perigee.py``. The script
checks its own results and exits with an error if they are wrong.
"""

from __future__ import annotations

import math

import numpy as np

import laskin as lk
from laskin.ode import Action, DormandPrince853, Event

MU = 3.986004418e14  # Earth gravitational parameter, m^3/s^2


def two_body(t: float, y: lk.diff.Gradient) -> lk.diff.Gradient:
    """Point-mass gravity: state ``[x, y, z, vx, vy, vz]`` in m and m/s."""
    r, v = y[:3], y[3:]
    return lk.concat([v, -MU * r / lk.norm(r) ** 3])


def main() -> None:
    # Perigee: radial velocity goes from negative to positive, so r . v increases through 0.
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

    assert result.sol is not None
    period = 2.0 * math.pi * math.sqrt(_semi_major_axis(y0) ** 3 / MU)
    print(f"status:            {result.status}")
    print(f"perigee time:      {float(result.t):.6f} s (analytic period {period:.6f} s)")
    print(f"state at perigee:  {np.asarray(result.y.value)}")
    print(f"jacobian shape:    {np.asarray(result.y.jacobian).shape}")
    print(f"state at 1000 s:   {np.asarray(result.sol(1000.0).value)}")

    assert result.status == "stopped_by_event"
    assert abs(float(result.t) - period) < 1e-3
    assert np.asarray(result.y.jacobian).shape == (6, 6)


def _semi_major_axis(y0: np.ndarray) -> float:
    r = float(np.linalg.norm(y0[:3]))
    v = float(np.linalg.norm(y0[3:]))
    return 1.0 / (2.0 / r - v * v / MU)


if __name__ == "__main__":
    main()
