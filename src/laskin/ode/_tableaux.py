"""Butcher tableaux for the explicit Runge-Kutta methods in :mod:`laskin.ode`.

A :class:`Tableau` holds ``s`` computed stages. ``a`` has ``s - 1`` rows: row ``i`` (0-based)
gives the coefficients of stages ``0..i`` for stage ``i + 1``. ``b`` and ``c`` have ``s``
entries. For a first-same-as-last (FSAL) method the last stage is the right-hand side at
the new point, so ``e`` and ``e3`` have ``s + 1`` entries; otherwise they have ``s``.
``e`` (and ``e3``) are the difference between the propagated weights and an embedded
lower-order formula, so the local error estimate is ``h * sum(e[i] * k[i])``.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as Frac
from functools import cache
from math import factorial
from typing import Literal, TypeAlias

__all__ = [
    "ADAMS_MAX_ORDER",
    "DORMAND_PRINCE_54",
    "DORMAND_PRINCE_853",
    "DP853_D",
    "DP853_EXTRA_A",
    "DP853_EXTRA_C",
    "RUNGE_KUTTA_4",
    "Tableau",
    "adams_bashforth_weights",
    "adams_dense_weights",
    "adams_error_constant",
    "adams_moulton_weights",
]

_Row: TypeAlias = tuple[float, ...]


@dataclass(frozen=True, slots=True)
class Tableau:
    """An explicit Runge-Kutta tableau, optionally with embedded error weights."""

    name: str
    order: int
    a: tuple[_Row, ...]
    b: _Row
    c: _Row
    fsal: bool
    e: _Row | None = None
    e3: _Row | None = None
    error_order: int = 0

    def __post_init__(self) -> None:
        s = len(self.b)
        if len(self.c) != s:
            raise ValueError(f"{self.name}: c has {len(self.c)} entries, expected {s}")
        if len(self.a) != s - 1 or any(len(r) != i + 1 for i, r in enumerate(self.a)):
            raise ValueError(f"{self.name}: a must have {s - 1} rows of lengths 1..{s - 1}")
        n_err = s + 1 if self.fsal else s
        for label, w in (("e", self.e), ("e3", self.e3)):
            if w is not None and len(w) != n_err:
                raise ValueError(f"{self.name}: {label} has {len(w)} entries, expected {n_err}")
        if self.e3 is not None and self.e is None:
            raise ValueError(f"{self.name}: e3 requires e")

    @property
    def stages(self) -> int:
        """Number of computed stages, not counting the FSAL evaluation."""
        return len(self.b)

    def arrays(
        self,
    ) -> tuple[tuple[_Row, ...], _Row, _Row, _Row | None, _Row | None, bool]:
        """Arguments for :func:`laskin.ode._kernels.rk_step`, after ``f0``."""
        return self.a, self.b, self.c, self.e, self.e3, self.fsal


def _fl(*xs: Frac) -> _Row:
    return tuple(float(x) for x in xs)


# --- Classical Runge-Kutta 4 ---------------------------------------------------------------
# W. Kutta, "Beitrag zur naeherungsweisen Integration totaler Differentialgleichungen",
# Zeitschrift fuer Mathematik und Physik 46 (1901), pp. 435-453. Also Hairer, Norsett and
# Wanner, "Solving Ordinary Differential Equations I", 2nd ed., Springer 1993, section II.1,
# Table 1.2 (the "classical" method). No embedded estimate.
RUNGE_KUTTA_4 = Tableau(
    name="RK4",
    order=4,
    a=(_fl(Frac(1, 2)), _fl(Frac(0), Frac(1, 2)), _fl(Frac(0), Frac(0), Frac(1))),
    b=_fl(Frac(1, 6), Frac(1, 3), Frac(1, 3), Frac(1, 6)),
    c=_fl(Frac(0), Frac(1, 2), Frac(1, 2), Frac(1)),
    fsal=False,
)

# --- Dormand-Prince 5(4) -------------------------------------------------------------------
# J. R. Dormand and P. J. Prince, "A family of embedded Runge-Kutta formulae", Journal of
# Computational and Applied Mathematics 6 (1980), pp. 19-26, the DOPRI5 coefficients in
# Table 5 (order 5 solution ``b``, embedded order 4 solution ``b_hat``). The same table is
# reprinted in Hairer, Norsett and Wanner (1993), section II.5, Table 5.2. ``e`` is
# ``b - b_hat`` with the FSAL stage (``b`` is zero there).
_DP5_B_HAT = (
    Frac(5179, 57600),
    Frac(0),
    Frac(7571, 16695),
    Frac(393, 640),
    Frac(-92097, 339200),
    Frac(187, 2100),
    Frac(1, 40),
)
_DP5_B = (
    Frac(35, 384),
    Frac(0),
    Frac(500, 1113),
    Frac(125, 192),
    Frac(-2187, 6784),
    Frac(11, 84),
    Frac(0),
)
DORMAND_PRINCE_54 = Tableau(
    name="DP54",
    order=5,
    a=(
        _fl(Frac(1, 5)),
        _fl(Frac(3, 40), Frac(9, 40)),
        _fl(Frac(44, 45), Frac(-56, 15), Frac(32, 9)),
        _fl(Frac(19372, 6561), Frac(-25360, 2187), Frac(64448, 6561), Frac(-212, 729)),
        _fl(Frac(9017, 3168), Frac(-355, 33), Frac(46732, 5247), Frac(49, 176), Frac(-5103, 18656)),
    ),
    b=_fl(*_DP5_B[:6]),
    c=_fl(Frac(0), Frac(1, 5), Frac(3, 10), Frac(4, 5), Frac(8, 9), Frac(1)),
    fsal=True,
    e=_fl(*(b - bh for b, bh in zip(_DP5_B, _DP5_B_HAT, strict=True))),
    error_order=4,
)

# --- Dormand-Prince 8(5,3) -----------------------------------------------------------------
# E. Hairer, S. P. Norsett and G. Wanner, "Solving Ordinary Differential Equations I:
# Nonstiff Problems", 2nd ed., Springer 1993, section II.5, and the DOP853 Fortran code that
# accompanies it (http://www.unige.ch/~hairer/software.html, file dop853.f), which is based on
# P. J. Prince and J. R. Dormand, "High order embedded Runge-Kutta formulae", Journal of
# Computational and Applied Mathematics 7 (1981), pp. 67-75. These are the published decimal
# values, 12 stages plus the FSAL stage. ``e`` is the order 8 minus order 5 weights and
# ``e3`` the order 8 minus order 3 weights; combining the two into one error norm is the
# step-size controller's job.
_DP8_A = (
    (0.05260015195876773,),
    (
        0.0197250569845379,
        0.0591751709536137,
    ),
    (
        0.02958758547680685,
        0.0,
        0.08876275643042054,
    ),
    (
        0.2413651341592667,
        0.0,
        -0.8845494793282861,
        0.924834003261792,
    ),
    (
        0.037037037037037035,
        0.0,
        0.0,
        0.17082860872947386,
        0.12546768756682242,
    ),
    (
        0.037109375,
        0.0,
        0.0,
        0.17025221101954405,
        0.06021653898045596,
        -0.017578125,
    ),
    (
        0.03709200011850479,
        0.0,
        0.0,
        0.17038392571223998,
        0.10726203044637328,
        -0.015319437748624402,
        0.008273789163814023,
    ),
    (
        0.6241109587160757,
        0.0,
        0.0,
        -3.3608926294469414,
        -0.868219346841726,
        27.59209969944671,
        20.154067550477894,
        -43.48988418106996,
    ),
    (
        0.47766253643826434,
        0.0,
        0.0,
        -2.4881146199716677,
        -0.590290826836843,
        21.230051448181193,
        15.279233632882423,
        -33.28821096898486,
        -0.020331201708508627,
    ),
    (
        -0.9371424300859873,
        0.0,
        0.0,
        5.186372428844064,
        1.0914373489967295,
        -8.149787010746927,
        -18.52006565999696,
        22.739487099350505,
        2.4936055526796523,
        -3.0467644718982196,
    ),
    (
        2.273310147516538,
        0.0,
        0.0,
        -10.53449546673725,
        -2.0008720582248625,
        -17.9589318631188,
        27.94888452941996,
        -2.8589982771350235,
        -8.87285693353063,
        12.360567175794303,
        0.6433927460157636,
    ),
)
_DP8_B = (
    0.054293734116568765,
    0.0,
    0.0,
    0.0,
    0.0,
    4.450312892752409,
    1.8915178993145003,
    -5.801203960010585,
    0.3111643669578199,
    -0.1521609496625161,
    0.20136540080403034,
    0.04471061572777259,
)
_DP8_C = (
    0.0,
    0.05260015195876773,
    0.0789002279381516,
    0.1183503419072274,
    0.2816496580927726,
    0.3333333333333333,
    0.25,
    0.3076923076923077,
    0.6512820512820513,
    0.6,
    0.8571428571428571,
    1.0,
)
_DP8_E5 = (
    0.01312004499419488,
    0.0,
    0.0,
    0.0,
    0.0,
    -1.2251564463762044,
    -0.4957589496572502,
    1.6643771824549864,
    -0.35032884874997366,
    0.3341791187130175,
    0.08192320648511571,
    -0.022355307863886294,
    0.0,
)
_DP8_E3 = (
    -0.18980075407240762,
    0.0,
    0.0,
    0.0,
    0.0,
    4.450312892752409,
    1.8915178993145003,
    -5.801203960010585,
    -0.4226823213237919,
    -0.1521609496625161,
    0.20136540080403034,
    0.02265179219836082,
    0.0,
)

DORMAND_PRINCE_853 = Tableau(
    name="DP853",
    order=8,
    a=_DP8_A,
    b=_DP8_B,
    c=_DP8_C,
    fsal=True,
    e=_DP8_E5,
    e3=_DP8_E3,
    error_order=5,
)

# --- Dormand-Prince 8(5,3) dense output ----------------------------------------------------
# The 7th-order continuous extension of Hairer, Norsett and Wanner, "Solving Ordinary
# Differential Equations I", 2nd ed., section II.6, as published in the DOP853 code (dop853.f,
# coefficients C14-C16, A141-A169 and D41-D47 ... D76; http://www.unige.ch/~hairer/software.html).
# It needs three stages beyond the 12 of the method (stages 14 to 16; stage 13 is the FSAL
# evaluation). The values are the published decimals, transcribed from the coefficient table
# that accompanies the SciPy package (BSD-3-Clause), which reproduces dop853.f.
# ``DP853_EXTRA_C[i]`` and ``DP853_EXTRA_A[i]`` are the node and the row of coefficients of
# extra stage ``i`` over the stages before it (13 stages, then the earlier extras).
# ``DP853_D[j]`` weights all 16 stages in coefficient ``j + 3`` of the interpolant.
DP853_EXTRA_C: tuple[float, ...] = (
    0.1,
    0.2,
    0.7777777777777778,
)

DP853_EXTRA_A: tuple[tuple[float, ...], ...] = (
    (
        0.056167502283047954,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.25350021021662483,
        -0.2462390374708025,
        -0.12419142326381637,
        0.15329179827876568,
        0.00820105229563469,
        0.007567897660545699,
        -0.008298,
    ),
    (
        0.03183464816350214,
        0.0,
        0.0,
        0.0,
        0.0,
        0.028300909672366776,
        0.053541988307438566,
        -0.05492374857139099,
        0.0,
        0.0,
        -0.00010834732869724932,
        0.0003825710908356584,
        -0.00034046500868740456,
        0.1413124436746325,
    ),
    (
        -0.42889630158379194,
        0.0,
        0.0,
        0.0,
        0.0,
        -4.697621415361164,
        7.683421196062599,
        4.06898981839711,
        0.3567271874552811,
        0.0,
        0.0,
        0.0,
        -0.0013990241651590145,
        2.9475147891527724,
        -9.15095847217987,
    ),
)

DP853_D: tuple[tuple[float, ...], ...] = (
    (
        -8.428938276109013,
        0.0,
        0.0,
        0.0,
        0.0,
        0.5667149535193777,
        -3.0689499459498917,
        2.38466765651207,
        2.117034582445028,
        -0.871391583777973,
        2.2404374302607883,
        0.6315787787694688,
        -0.08899033645133331,
        18.148505520854727,
        -9.194632392478356,
        -4.436036387594894,
    ),
    (
        10.427508642579134,
        0.0,
        0.0,
        0.0,
        0.0,
        242.28349177525817,
        165.20045171727028,
        -374.5467547226902,
        -22.113666853125306,
        7.733432668472264,
        -30.674084731089398,
        -9.332130526430229,
        15.697238121770845,
        -31.139403219565178,
        -9.35292435884448,
        35.81684148639408,
    ),
    (
        19.985053242002433,
        0.0,
        0.0,
        0.0,
        0.0,
        -387.0373087493518,
        -189.17813819516758,
        527.8081592054236,
        -11.57390253995963,
        6.8812326946963,
        -1.0006050966910838,
        0.7777137798053443,
        -2.778205752353508,
        -60.19669523126412,
        84.32040550667716,
        11.99229113618279,
    ),
    (
        -25.69393346270375,
        0.0,
        0.0,
        0.0,
        0.0,
        -154.18974869023643,
        -231.5293791760455,
        357.6391179106141,
        93.40532418362432,
        -37.45832313645163,
        104.0996495089623,
        29.8402934266605,
        -43.53345659001114,
        96.32455395918828,
        -39.17726167561544,
        -149.72683625798564,
    ),
)


# --- Adams methods ------------------------------------------------------------------------
#
# The Adams-Bashforth and Adams-Moulton formulas of order ``p`` integrate the polynomial that
# interpolates ``f`` at ``p`` equally spaced past points (Bashforth, nodes 0, -1, ..., -(p-1)
# in units of the step) or at the new point and ``p - 1`` past points (Moulton, nodes 1, 0,
# ..., -(p-2)), over one step: Hairer, Norsett and Wanner, "Solving Ordinary Differential
# Equations I", 2nd ed., section III.1, formulas (1.5) and (1.9) with Tables 1.1 and 1.2. The
# weights are computed here in exact rational arithmetic from that definition, so no table is
# copied. The local error of a formula is ``C * h^(p+1) * y^(p+1)`` with
# ``C = (1/p!) * integral over [0, 1] of prod(s - s_i) ds`` (same book, (2.3) and Theorem 2.1).

ADAMS_MAX_ORDER = 12

_Poly: TypeAlias = list[Frac]  # coefficients of s^0, s^1, ...


def _poly_mul(a: _Poly, b: _Poly) -> _Poly:
    out = [Frac(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += x * y
    return out


def _antiderivative(a: _Poly) -> _Poly:
    """Antiderivative that vanishes at zero."""
    return [Frac(0), *(c / (m + 1) for m, c in enumerate(a))]


def _nodes(kind: Literal["bashforth", "moulton"], p: int) -> tuple[int, ...]:
    if kind == "bashforth":
        return tuple(-j for j in range(p))
    return tuple(1 - j for j in range(p))


def _lagrange(nodes: tuple[int, ...]) -> list[_Poly]:
    """Coefficients of the Lagrange basis polynomials of the nodes."""
    basis = []
    for j, xj in enumerate(nodes):
        poly: _Poly = [Frac(1)]
        for i, xi in enumerate(nodes):
            if i != j:
                poly = _poly_mul(poly, [Frac(-xi, xj - xi), Frac(1, xj - xi)])
        basis.append(poly)
    return basis


def _check_adams_order(p: int) -> None:
    # One order above the public maximum is allowed: Adams-Bashforth estimates its error from
    # the next higher formula.
    if not 1 <= p <= ADAMS_MAX_ORDER + 1:
        raise ValueError(f"order must be between 1 and {ADAMS_MAX_ORDER + 1}, got {p}")


@cache
def _weights(kind: Literal["bashforth", "moulton"], p: int) -> tuple[float, ...]:
    _check_adams_order(p)
    out = []
    for poly in _lagrange(_nodes(kind, p)):
        anti = _antiderivative(poly)
        out.append(float(sum(anti, Frac(0))))
    return tuple(out)


def adams_bashforth_weights(p: int) -> tuple[float, ...]:
    """Weights of the order-``p`` Adams-Bashforth formula on ``f_n, f_(n-1), ...``."""
    return _weights("bashforth", p)


def adams_moulton_weights(p: int) -> tuple[float, ...]:
    """Weights of the order-``p`` Adams-Moulton formula on ``f_(n+1), f_n, ...``."""
    return _weights("moulton", p)


@cache
def adams_error_constant(kind: Literal["bashforth", "moulton"], p: int) -> Frac:
    """Error constant ``C`` of the order-``p`` formula (local error ``C h^(p+1) y^(p+1)``)."""
    _check_adams_order(p)
    poly: _Poly = [Frac(1)]
    for x in _nodes(kind, p):
        poly = _poly_mul(poly, [Frac(-x), Frac(1)])
    return sum(_antiderivative(poly), Frac(0)) / factorial(p)


@cache
def adams_dense_weights(
    kind: Literal["bashforth", "moulton"], p: int
) -> tuple[tuple[float, ...], ...]:
    """Power-basis weights of the continuous extension of an order-``p`` Adams step.

    Entry ``[m - 1][j]`` multiplies ``h * f_j`` in the coefficient of ``x^m``, ``m = 1..p``,
    where ``f_j`` is the derivative at node ``j`` of the formula (for Moulton the new point
    first) and ``x`` is the fraction of the step. It is the integral from 0 to ``x`` of the
    Lagrange basis polynomials of the nodes, so at ``x = 1`` it reproduces the formula.
    """
    _check_adams_order(p)
    antis = [_antiderivative(b) for b in _lagrange(_nodes(kind, p))]
    return tuple(tuple(float(a[m]) for a in antis) for m in range(1, p + 1))
