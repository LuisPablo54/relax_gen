"""Comparisons under Deb's feasibility rules.

Order: feasible before infeasible; among infeasible, lower violation ``V``; among feasible,
lower internal objective ``F``. With ``V is None`` (no constraints) every helper reduces
exactly to the plain comparison on ``F``.
"""

from __future__ import annotations

import numpy as np


def deb_fitness(F: np.ndarray, V: np.ndarray | None) -> np.ndarray:
    """Scalar fitness whose ordering follows Deb's rules (no penalty coefficients).

    Parameters
    ----------
    F : numpy.ndarray
        Internal objective values, shape ``(n,)``.
    V : numpy.ndarray or None
        Total constraint violations, shape ``(n,)``; ``None`` returns ``F`` itself.

    Returns
    -------
    numpy.ndarray
        ``F`` for feasible individuals and ``f_max + V`` for infeasible ones, where ``f_max``
        is the worst finite feasible value (0.0 if there is none).
    """
    if V is None:
        return F
    feasible = V == 0
    finite_feasible = feasible & np.isfinite(F)
    f_max = float(F[finite_feasible].max()) if finite_feasible.any() else 0.0
    return np.where(feasible, F, f_max + V)


def best_index(F: np.ndarray, V: np.ndarray | None) -> int:
    """Index of the best individual (first one on ties)."""
    if V is None:
        return int(np.argmin(F))
    return int(np.lexsort((F, V))[0])


def better_or_equal(F1: np.ndarray, V1: np.ndarray | None,
                    F2: np.ndarray, V2: np.ndarray | None) -> np.ndarray:
    """Element-wise ``(F1, V1)`` is at least as good as ``(F2, V2)``."""
    if V1 is None:
        return F1 <= F2
    return (V1 < V2) | ((V1 == V2) & (F1 <= F2))
