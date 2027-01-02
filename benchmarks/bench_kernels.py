"""Time the v0.4 kernels: FFT, k-means, DBSCAN, Gragg-Bulirsch-Stoer, Adams and Taylor.

Run ``python benchmarks/bench_kernels.py`` (add ``--profile`` for a cProfile listing of the
slowest kernels). The script reports times and always exits with status 0, so it never fails
CI. Where SciPy has the same computation the ratio laskin/SciPy is shown too. The output is
input for the Rust core spec. Results are only comparable on one fixed machine.
"""
from __future__ import annotations

import argparse
import cProfile
import pstats
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import numpy as np
import scipy.fft
from numpy.typing import NDArray

from laskin import cluster, fft
from laskin.diff import Taylor
from laskin.ode import AdamsBashforth, AdamsMoulton, DormandPrince853, GraggBulirschStoer

Vec = NDArray[np.float64]

MU = 3.986004418e14


def kepler(t: float, y: Vec) -> Vec:
    r = y[:3]
    return np.concatenate([y[3:], -MU * r / float(np.linalg.norm(r)) ** 3])


def _kepler_y0() -> tuple[Vec, float]:
    a, e = 7.0e6, 0.1
    v = float(np.sqrt(MU / a * (1 + e) / (1 - e)))
    period = float(2 * np.pi * np.sqrt(a**3 / MU))
    return np.array([a * (1 - e), 0.0, 0.0, 0.0, v, 0.0]), period


@dataclass(frozen=True)
class Kernel:
    name: str
    run: Callable[[], object]
    reference: Callable[[], object] | None = None


def _kernels() -> list[Kernel]:
    rng = np.random.default_rng(0)
    signal = rng.standard_normal(2**16)
    signal_odd = rng.standard_normal(2**15 + 1)
    centres = ([0, 0, 0], [6, 0, 0], [0, 6, 0], [0, 0, 6])
    blobs = np.concatenate([rng.standard_normal((1500, 3)) * 0.5 + c for c in centres])
    y0, period = _kepler_y0()
    span = (0.0, 5.0 * period)
    atol = np.array([1e-6, 1e-6, 1e-6, 1e-9, 1e-9, 1e-9])
    taylor_x = np.array([0.7, 1.3, -0.4])

    def taylor_eval() -> object:
        x, y, z = Taylor.variables(taylor_x, order=5)
        return np.exp(x * y) * np.sin(z) + x**3 / (y + 2.0)

    def ode(solver: object) -> Callable[[], object]:
        return partial(solver.solve, kepler, span, y0)  # type: ignore[attr-defined]

    ref = ode(DormandPrince853(1e-12, atol))
    return [
        Kernel("fft 2^16 complex", partial(fft.fft, signal), partial(scipy.fft.fft, signal)),
        Kernel(
            "dct-1 2^15+1", partial(fft.dct, signal_odd, 1), partial(scipy.fft.dct, signal_odd, 1)
        ),
        Kernel("hadamard 2^16", partial(fft.hadamard, signal)),
        Kernel("kmeans 6000x3 k=4", lambda: cluster.kmeans(blobs, 4, np.random.default_rng(1))),
        Kernel(
            "fuzzy kmeans 6000x3 k=4",
            lambda: cluster.fuzzy_kmeans(blobs, 4, np.random.default_rng(1)),
        ),
        Kernel("dbscan 6000x3", partial(cluster.dbscan, blobs, 0.4, 5)),
        Kernel("gbs kepler 5 orbits", ode(GraggBulirschStoer(1e-12, atol)), ref),
        Kernel("adams-bashforth 6 kepler", ode(AdamsBashforth(1e-12, atol, order=6)), ref),
        Kernel("adams-moulton 6 kepler", ode(AdamsMoulton(1e-12, atol, order=6)), ref),
        Kernel("taylor 3 vars order 5", taylor_eval),
    ]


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
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--profile", action="store_true", help="cProfile the three slowest kernels")
    args = parser.parse_args()
    print(f"{'kernel':30}{'laskin s':>11}{'reference s':>13}{'ratio':>8}")
    rows = []
    for k in _kernels():
        t = best_time(k.run, args.repeats)
        t_ref = best_time(k.reference, args.repeats) if k.reference is not None else None
        rows.append((t, k))
        ref = f"{t_ref:13.5f}" if t_ref is not None else f"{'-':>13}"
        ratio = f"{t / t_ref:8.2f}" if t_ref is not None else f"{'-':>8}"
        print(f"{k.name:30}{t:11.5f}{ref}{ratio}")
    rows.sort(key=lambda r: r[0], reverse=True)
    print("slowest: " + ", ".join(f"{k.name} ({t:.3f} s)" for t, k in rows[:3]))
    print("reference: scipy.fft for fft and dct, DormandPrince853 (same tolerances) for the ODE")
    if args.profile:
        for _, k in rows[:3]:
            prof = cProfile.Profile()
            prof.runcall(k.run)
            print(f"\n=== profile: {k.name}")
            pstats.Stats(prof).sort_stats("tottime").print_stats(10)


if __name__ == "__main__":
    main()
