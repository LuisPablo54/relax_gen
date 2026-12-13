"""Continuous Boltzmann univariate marginal distribution algorithm (BUMDA)."""

from __future__ import annotations

import math

import numpy as np

from ..core.base import BaseOptimizer
from ..core.objective import Objective
from ..core.rng import SeedType
from ..core.tracking import BestTracker
from ..core.validation import check_float


class EDA(BaseOptimizer):
    """Estimation of distribution algorithm (continuous BUMDA).

    Each generation fits an independent normal distribution per variable to the best
    individuals, weighted by fitness, and samples a new population from it. The best
    solution found so far is always kept.

    Parameters
    ----------
    population_size : int, default 100
        Number of individuals (>= 4).
    generations : int, default 100
        Number of generations (>= 1).
    selection_ratio : float, default 0.5
        Fraction of the population used to fit the model, in ``(0, 1]``.
    min_sigma : float, default 1e-6
        Lower bound of the standard deviation as a fraction of each bound's width, in ``(0, 0.5]``.
    seed : int, numpy.random.Generator or None, default None
        Random seed.
    verbose : bool or int, default False
        Log progress every 10 (``True``) or ``N`` generations.

    Examples
    --------
    >>> import numpy as np
    >>> from relaxgen import EDA
    >>> eda = EDA(population_size=50, generations=100, seed=0)
    >>> res = eda.minimize(lambda x: np.sum(x**2), bounds=[(-5.12, 5.12)] * 3)
    >>> bool(res.fun < 1e-4)
    True
    """

    _min_population_size = 4

    def __init__(self, *, population_size: int = 100, generations: int = 100,
                 selection_ratio: float = 0.5, min_sigma: float = 1e-6,
                 seed: SeedType = None, verbose: bool | int = False) -> None:
        super().__init__(population_size=population_size, generations=generations,
                         seed=seed, verbose=verbose)
        self.selection_ratio = check_float("selection_ratio", selection_ratio, low=0.0, high=1.0,
                                           low_inclusive=False)
        self.min_sigma = check_float("min_sigma", min_sigma, low=0.0, high=0.5,
                                     low_inclusive=False)

    def _optimize(self, objective: Objective, bounds: np.ndarray,
                  rng: np.random.Generator, tracker: BestTracker) -> None:
        N, d = self.population_size, bounds.shape[0]
        low, high = bounds[:, 0], bounds[:, 1]
        width = high - low
        n_sel = min(N, max(2, math.ceil(self.selection_ratio * N)))

        X = rng.uniform(low, high, size=(N, d))
        F = objective(X)
        tracker.update(X, F)
        tracker.record(0)

        for k in range(1, self.generations + 1):
            order = np.argsort(F, kind="stable")
            elite = order[np.isfinite(F[order])][:n_sel]
            if elite.size < 2:
                X_new = rng.uniform(low, high, size=(N - 1, d))
            else:
                F_elite, X_elite = F[elite], X[elite]
                w = (F_elite.max() - F_elite) + 1.0
                w_sum = w.sum()
                mu = w @ X_elite / w_sum
                var = w @ (X_elite - mu) ** 2 / w_sum
                sigma = np.clip(np.sqrt(var), self.min_sigma * width, width / 2)
                X_new = np.clip(rng.normal(mu, sigma, size=(N - 1, d)), low, high)

            F_new = objective(X_new)
            X = np.vstack([tracker.x, X_new])
            F = np.concatenate([[tracker.f], F_new])
            tracker.update(X, F)
            tracker.record(k)
