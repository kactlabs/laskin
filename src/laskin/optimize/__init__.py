"""laskin.optimize: one ``minimize()`` and one ``OptimizeResult`` for every optimizer."""

from laskin.optimize._minimize import Constraint, OptimizeResult, minimize

__all__ = ["Constraint", "OptimizeResult", "minimize"]
