"""Differential evolution (DE/rand/1/bin)."""

from __future__ import annotations

import numpy as np

from ..core.base import BaseOptimizer
from ..core.objective import Objective
from ..core.rng import SeedType
from ..core.tracking import BestTracker
from ..core.validation import check_float


class DifferentialEvolution(BaseOptimizer):
    """Differential evolution, DE/rand/1/bin with synchronous replacement.

    Parameters
    ----------
    population_size : int, default 50
        Number of individuals (>= 4).
    generations : int, default 200
        Number of generations (>= 1).
    mutation : float, default 0.8
        Differential weight ``F``, in ``(0, 2]``.
    crossover : float, default 0.9
        Crossover probability ``CR``, in ``[0, 1]``.
    seed : int, numpy.random.Generator or None, default None
        Random seed.
    verbose : bool or int, default False
        Log progress every 10 (``True``) or ``N`` generations.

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
                 mutation: float = 0.8, crossover: float = 0.9,
                 seed: SeedType = None, verbose: bool | int = False) -> None:
        super().__init__(population_size=population_size, generations=generations,
                         seed=seed, verbose=verbose)
        self.mutation = check_float("mutation", mutation, low=0.0, high=2.0, low_inclusive=False)
        self.crossover = check_float("crossover", crossover, low=0.0, high=1.0)

    def _optimize(self, objective: Objective, bounds: np.ndarray,
                  rng: np.random.Generator, tracker: BestTracker) -> None:
        N, d = self.population_size, bounds.shape[0]
        low, high = bounds[:, 0], bounds[:, 1]
        rows = np.arange(N)

        X = rng.uniform(low, high, size=(N, d))
        F = objective(X)
        tracker.update(X, F)
        tracker.record(0)

        for k in range(1, self.generations + 1):
            # Three distinct indices per row, all different from the row index i.
            r = np.argsort(rng.random((N, N - 1)), axis=1)[:, :3]
            r += r >= rows[:, None]
            V = X[r[:, 0]] + self.mutation * (X[r[:, 1]] - X[r[:, 2]])
            j_rand = rng.integers(d, size=N)
            mask = rng.random((N, d)) < self.crossover
            mask[rows, j_rand] = True
            U = np.clip(np.where(mask, V, X), low, high)

            F_trial = objective(U)
            accept = F_trial <= F
            X = np.where(accept[:, None], U, X)
            F = np.where(accept, F_trial, F)
            tracker.update(X, F)
            tracker.record(k)
