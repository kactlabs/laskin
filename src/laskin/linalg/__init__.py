"""laskin.linalg: matrix decompositions and related functions."""

from laskin.linalg._decompositions import (
    EigenResult,
    LUResult,
    QRResult,
    SchurResult,
    SVDResult,
    cholesky,
    cond,
    eig,
    eigh,
    expm,
    is_psd,
    lu,
    qr,
    schur,
    svd,
)
from laskin.linalg._solve import det, inv, solve

__all__ = [
    "EigenResult",
    "LUResult",
    "QRResult",
    "SVDResult",
    "SchurResult",
    "cholesky",
    "cond",
    "det",
    "eig",
    "eigh",
    "expm",
    "inv",
    "is_psd",
    "lu",
    "qr",
    "schur",
    "solve",
    "svd",
]
