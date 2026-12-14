"""Read-only snapshots passed to user callbacks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


def readonly(array: ArrayLike) -> np.ndarray:
    """Return a read-only float64 copy of ``array``."""
    out = np.array(array, dtype=np.float64)
    out.flags.writeable = False
    return out


@dataclass(frozen=True)
class GenerationState:
    """State of an optimizer at the end of a generation.

    Attributes
    ----------
    generation : int
        Generation number (0 is the initial population).
    x : numpy.ndarray
        Best solution found so far.
    fun : float
        Objective value of ``x`` in the user's scale.
    constraint_violation : float
        Total constraint violation of ``x``.
    feasible : bool
        Whether ``x`` satisfies all constraints.
    nfev : int
        Number of evaluated individuals so far.
    history : numpy.ndarray
        Best-so-far objective values, shape ``(generation + 1,)``.
    population : numpy.ndarray
        Current population, shape ``(n, d)``.
    population_fun : numpy.ndarray
        Objective values of the population in the user's scale.
    population_violation : numpy.ndarray
        Constraint violations of the population (zeros without constraints).
    """

    generation: int
    x: np.ndarray
    fun: float
    constraint_violation: float
    feasible: bool
    nfev: int
    history: np.ndarray
    population: np.ndarray
    population_fun: np.ndarray
    population_violation: np.ndarray


@dataclass(frozen=True)
class RegressionState:
    """State of a [`SymbolicRegressor`][relaxgen.SymbolicRegressor] at the end of a generation.

    Attributes
    ----------
    generation : int
        Generation number (0 is the initial population).
    expression : str
        Best expression found so far.
    fitness : float
        Penalized fitness of the best expression.
    best_tree : Node
        Copy of the best expression tree.
    history : numpy.ndarray
        Best-so-far fitness values, shape ``(generation + 1,)``.
    """

    generation: int
    expression: str
    fitness: float
    best_tree: object
    history: np.ndarray
