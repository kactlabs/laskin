"""Benchmark plain-input DOP853 propagation against SciPy ``DOP853`` (requirement 19.6).

Run ``python benchmarks/bench_ode_vs_scipy.py`` (add ``--profile`` for a cProfile listing).
The script reports ratios and always exits with status 0, so it never fails CI. Both solvers
get identical ``rtol`` and ``atol`` and the same right-hand side. Results are only
comparable on one fixed machine.
"""

from __future__ import annotations

import argparse
import cProfile
import math
import pstats
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

from laskin.ode import DormandPrince853

Vec = NDArray[np.float64]
Rhs = Callable[[float, Vec], Vec]

MU = 3.986004418e14
TARGET_RATIO = 2.0


def kepler(t: float, y: Vec) -> Vec:
    r = y[:3]
    return np.concatenate([y[3:], -MU * r / float(np.linalg.norm(r)) ** 3])


def van_der_pol(t: float, y: Vec) -> Vec:
    return np.array([y[1], 5.0 * (1.0 - y[0] ** 2) * y[1] - y[0]])


def lorenz(t: float, y: Vec) -> Vec:
    return np.array([10.0 * (y[1] - y[0]), y[0] * (28.0 - y[2]) - y[1], y[0] * y[1] - 8 / 3 * y[2]])


@dataclass(frozen=True)
class Case:
    name: str
    rhs: Rhs
    y0: Vec
    t_end: float
    rtol: float
    atol: float


def _kepler_case(rtol: float, atol: float) -> Case:
    a = 7.0e6
    e = 0.3
    v = math.sqrt(MU / a * (1 + e) / (1 - e))
    period = 2 * math.pi * math.sqrt(a**3 / MU)
    y0 = np.array([a * (1 - e), 0.0, 0.0, 0.0, v, 0.0])
    return Case(f"kepler 10 orbits rtol={rtol:g}", kepler, y0, 10 * period, rtol, atol)


CASES = [
    _kepler_case(1e-9, 1e-6),
    _kepler_case(1e-12, 1e-9),
    Case("van der Pol mu=5", van_der_pol, np.array([2.0, 0.0]), 30.0, 1e-10, 1e-12),
    Case("lorenz", lorenz, np.array([1.0, 1.0, 1.0]), 20.0, 1e-10, 1e-12),
]


def run_laskin(c: Case) -> tuple[Vec, int]:
    res = DormandPrince853(c.rtol, c.atol).solve(c.rhs, (0.0, c.t_end), c.y0)
    return np.asarray(res.y), res.n_evaluations


def run_scipy(c: Case) -> tuple[Vec, int]:
    res = solve_ivp(c.rhs, (0.0, c.t_end), c.y0, method="DOP853", rtol=c.rtol, atol=c.atol)
    return res.y[:, -1], int(res.nfev)


def best_time(fn: Callable[[], object], repeats: int) -> float:
    fn()  # warm-up
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--profile", action="store_true", help="cProfile laskin on each case")
    args = parser.parse_args()

    print(f"{'case':34}{'laskin s':>10}{'scipy s':>10}{'ratio':>7}{'nfev L/S':>14}")
    ratios = []
    for c in CASES:
        t_l = best_time(partial(run_laskin, c), args.repeats)
        t_s = best_time(partial(run_scipy, c), args.repeats)
        (_, n_l), (_, n_s) = run_laskin(c), run_scipy(c)
        ratios.append(t_l / t_s)
        print(f"{c.name:34}{t_l:10.4f}{t_s:10.4f}{t_l / t_s:7.2f}{f'{n_l}/{n_s}':>14}")
    worst = max(ratios)
    verdict = "meets" if worst <= TARGET_RATIO else "MISSES"
    print(f"worst ratio {worst:.2f} {verdict} the {TARGET_RATIO:g}x target (reported only)")

    if args.profile:
        for c in CASES:
            prof = cProfile.Profile()
            prof.runcall(run_laskin, c)
            print(f"\n=== profile: {c.name}")
            pstats.Stats(prof).sort_stats("tottime").print_stats(12)


if __name__ == "__main__":
    main()
