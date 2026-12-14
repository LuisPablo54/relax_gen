"""Differential evolution (DE/x/y/bin)."""

from __future__ import annotations

import numpy as np

from ..core.base import BaseOptimizer
from ..core.boundary import BOUNDARY_MODES, apply_boundary
from ..core.objective import Objective
from ..core.ranking import best_index, better_or_equal
from ..core.rng import SeedType
from ..core.tracking import BestTracker
from ..core.validation import check_choice, check_float

STRATEGIES = ("rand/1/bin", "best/1/bin", "current-to-best/1/bin", "rand/2/bin")


class DifferentialEvolution(BaseOptimizer):
    """Differential evolution with binomial crossover and synchronous replacement.

    Parameters
    ----------
    population_size : int, default 50
        Number of individuals (>= 4; >= 6 for ``"rand/2/bin"``).
    generations : int, default 200
        Maximum number of generations (>= 1).
    mutation : float, default 0.8
        Differential weight ``F``, in ``(0, 2]``.
    crossover : float, default 0.9
        Crossover probability ``CR``, in ``[0, 1]``.
    strategy : {"rand/1/bin", "best/1/bin", "current-to-best/1/bin", "rand/2/bin"}, default "rand/1/bin"
        Mutation strategy. ``best`` variants converge faster, ``rand`` variants explore more.
    boundary : {"clip", "reflect", "random"}, default "clip"
        How trial vectors outside the bounds are repaired.
    seed : int, numpy.random.Generator or None, default None
        Random seed.
    verbose : bool or int, default False
        Log progress every 10 (``True``) or ``N`` generations.
    max_nfev, target, patience, tol
        Early-stopping criteria, see [`BaseOptimizer`][relaxgen.BaseOptimizer].

    Examples
    --------
    >>> import numpy as np
    >>> from relaxgen import DifferentialEvolution
    >>> de = DifferentialEvolution(population_size=40, generations=150, seed=0)
    >>> res = de.minimize(lambda x: np.sum(x**2), bounds=[(-5.12, 5.12)] * 3)
    >>> bool(res.fun < 1e-2)
    True
    """

    _min_population_size = 4

    def __init__(self, *, population_size: int = 50, generations: int = 200,
                 mutation: float = 0.8, crossover: float = 0.9, strategy: str = "rand/1/bin",
                 boundary: str = "clip", seed: SeedType = None, verbose: bool | int = False,
                 max_nfev: int | None = None, target: float | None = None,
                 patience: int | None = None, tol: float = 0.0) -> None:
        super().__init__(population_size=population_size, generations=generations, seed=seed,
                         verbose=verbose, max_nfev=max_nfev, target=target, patience=patience, tol=tol)
        self.mutation = check_float("mutation", mutation, low=0.0, high=2.0, low_inclusive=False)
        self.crossover = check_float("crossover", crossover, low=0.0, high=1.0)
        self.strategy = check_choice("strategy", strategy, STRATEGIES)
        if self.strategy == "rand/2/bin" and self.population_size < 6:
            raise ValueError("strategy 'rand/2/bin' requires population_size >= 6, "
                             f"got {self.population_size}")
        self.boundary = check_choice("boundary", boundary, BOUNDARY_MODES)

    def _mutants(self, X: np.ndarray, r: np.ndarray, b: int) -> np.ndarray:
        F = self.mutation
        if self.strategy == "rand/1/bin":
            return X[r[:, 0]] + F * (X[r[:, 1]] - X[r[:, 2]])
        if self.strategy == "best/1/bin":
            return X[b] + F * (X[r[:, 0]] - X[r[:, 1]])
        if self.strategy == "current-to-best/1/bin":
            return X + F * (X[b] - X) + F * (X[r[:, 0]] - X[r[:, 1]])
        return X[r[:, 0]] + F * (X[r[:, 1]] - X[r[:, 2]]) + F * (X[r[:, 3]] - X[r[:, 4]])

    def _optimize(self, objective: Objective, bounds: np.ndarray,
                  rng: np.random.Generator, tracker: BestTracker) -> None:
        N, d = self.population_size, bounds.shape[0]
        rows = np.arange(N)

        X = objective.transform(rng.uniform(bounds[:, 0], bounds[:, 1], size=(N, d)))
        F, V = objective.evaluate(X)
        tracker.update(X, F, V)
        if tracker.record(0):
            return

        for k in range(1, self.generations + 1):
            # Distinct indices per row, all different from the row index i.
            r = np.argsort(rng.random((N, N - 1)), axis=1)[:, :5]
            r += r >= rows[:, None]
            mutants = self._mutants(X, r, best_index(F, V))
            j_rand = rng.integers(d, size=N)
            mask = rng.random((N, d)) < self.crossover
            mask[rows, j_rand] = True
            U = apply_boundary(np.where(mask, mutants, X), bounds, self.boundary, rng)
            U = objective.transform(U)

            F_trial, V_trial = objective.evaluate(U)
            accept = better_or_equal(F_trial, V_trial, F, V)
            X = np.where(accept[:, None], U, X)
            F = np.where(accept, F_trial, F)
            if V is not None:
                V = np.where(accept, V_trial, V)
            tracker.update(X, F, V)
            if tracker.record(k):
                return
