"""Shared argument handling for the transforms in ``laskin.fft``."""
from __future__ import annotations

from typing import Literal

__all__ = ["Norm", "TransformType", "check_norm"]

TransformType = Literal[1, 2, 3, 4]
Norm = Literal["backward", "ortho", "forward"]
_NORMS = ("backward", "ortho", "forward")


def check_norm(name: str, norm: str) -> None:
    """Raise ``ValueError`` unless ``norm`` is ``"backward"``, ``"ortho"`` or ``"forward"``."""
    if norm not in _NORMS:
        raise ValueError(f"{name}: norm must be one of {_NORMS}, received {norm!r}")
