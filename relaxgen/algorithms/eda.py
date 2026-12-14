"""Continuous Boltzmann univariate/multivariate distribution algorithm (BUMDA)."""

from __future__ import annotations

import math

import numpy as np

from ..core.base import BaseOptimizer
from ..core.boundary import BOUNDARY_MODES, apply_boundary
from ..core.objective import Objective
from ..core.ranking import deb_fitness
from ..core.rng import SeedType
from ..core.tracking import BestTracker
from ..core.validation import check_choice, check_float

MODELS = ("univariate", "multivariate")


class EDA(BaseOptimizer):
    """Estimation of distribution algorithm (continuous BUMDA).

    Each generation fits a normal distribution to the best individuals, weighted by fitness,
    and samples a new population from it. The best solution found so far is always kept.

    Parameters
    ----------
    population_size : int, default 100
        Number of individuals (>= 4).
    generations : int, default 100
        Maximum number of generations (>= 1).
    selection_ratio : float, default 0.5
        Fraction of the population used to fit the model, in ``(0, 1]``.
    min_sigma : float, default 1e-6
        Lower bound of the standard deviation as a fraction of each bound's width, in ``(0, 0.5]``.
    model : {"univariate", "multivariate"}, default "univariate"
        ``"univariate"`` uses independent normals per variable; ``"multivariate"`` uses a full
        weighted covariance and handles correlated variables (e.g. curve fitting) much better.
    covariance_scale : float, default 1.5
        Inflation of the multivariate covariance, in ``[1, 3]``, to avoid premature collapse.
        If the multivariate model converges prematurely, increase it (e.g. 2.0) or use DE.
    boundary : {"clip", "reflect", "random"}, default "clip"
        How samples outside the bounds are repaired.
    seed : int, numpy.random.Generator or None, default None
        Random seed.
    verbose : bool or int, default False
        Log progress every 10 (``True``) or ``N`` generations.
    max_nfev, target, patience, tol
        Early-stopping criteria, see [`BaseOptimizer`][relaxgen.BaseOptimizer].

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
                 model: str = "univariate", covariance_scale: float = 1.5,
                 boundary: str = "clip", seed: SeedType = None, verbose: bool | int = False,
                 max_nfev: int | None = None, target: float | None = None,
                 patience: int | None = None, tol: float = 0.0) -> None:
        super().__init__(population_size=population_size, generations=generations, seed=seed,
                         verbose=verbose, max_nfev=max_nfev, target=target, patience=patience, tol=tol)
        self.selection_ratio = check_float("selection_ratio", selection_ratio, low=0.0, high=1.0,
                                           low_inclusive=False)
        self.min_sigma = check_float("min_sigma", min_sigma, low=0.0, high=0.5,
                                     low_inclusive=False)
        self.model = check_choice("model", model, MODELS)
        self.covariance_scale = check_float("covariance_scale", covariance_scale, low=1.0, high=3.0)
        self.boundary = check_choice("boundary", boundary, BOUNDARY_MODES)

    def _evals_per_generation(self) -> int:
        return self.population_size - 1

    def _sample_univariate(self, E: np.ndarray, w: np.ndarray, width: np.ndarray, n: int,
                           rng: np.random.Generator) -> np.ndarray:
        w_sum = w.sum()
        mu = w @ E / w_sum
        var = w @ (E - mu) ** 2 / w_sum
        sigma = np.clip(np.sqrt(var), self.min_sigma * width, width / 2)
        return rng.normal(mu, sigma, size=(n, E.shape[1]))

    def _sample_multivariate(self, E: np.ndarray, w: np.ndarray, width: np.ndarray, n: int,
                             rng: np.random.Generator) -> np.ndarray:
        w_sum = w.sum()
        mu = w @ E / w_sum
        D = E - mu
        jitter = np.diag((self.min_sigma * width) ** 2)
        C = self.covariance_scale * (w[:, None] * D).T @ D / w_sum + jitter
        c = np.minimum(1.0, (width / 2) / np.sqrt(np.diag(C)))
        C = C * np.outer(c, c)
        return mu + rng.standard_normal((n, E.shape[1])) @ _cholesky(C, jitter).T

    def _optimize(self, objective: Objective, bounds: np.ndarray,
                  rng: np.random.Generator, tracker: BestTracker) -> None:
        N, d = self.population_size, bounds.shape[0]
        low, high = bounds[:, 0], bounds[:, 1]
        width = high - low
        n_sel = min(N, max(2, math.ceil(self.selection_ratio * N)))
        sample = (self._sample_univariate if self.model == "univariate"
                  else self._sample_multivariate)

        X = objective.transform(rng.uniform(low, high, size=(N, d)))
        F, V = objective.evaluate(X)
        tracker.update(X, F, V)
        if tracker.record(0):
            return

        for k in range(1, self.generations + 1):
            S = deb_fitness(F, V)
            order = np.argsort(S, kind="stable")
            elite = order[np.isfinite(S[order])][:n_sel]
            if elite.size < 2:
                X_new = rng.uniform(low, high, size=(N - 1, d))
            else:
                S_elite = S[elite]
                w = (S_elite.max() - S_elite) + 1.0
                X_new = sample(X[elite], w, width, N - 1, rng)
            X_new = objective.transform(apply_boundary(X_new, bounds, self.boundary, rng))

            F_new, V_new = objective.evaluate(X_new)
            X = np.vstack([tracker.x, X_new])
            F = np.concatenate([[tracker.f], F_new])
            if V is not None:
                V = np.concatenate([[tracker.v], V_new])
            tracker.update(X, F, V)
            if tracker.record(k):
                return


def _cholesky(C: np.ndarray, jitter: np.ndarray) -> np.ndarray:
    """Cholesky factor of ``C``, adding growing jitter if needed; diagonal fallback."""
    for j in range(7):
        try:
            return np.linalg.cholesky(C if j == 0 else C + jitter * 10.0**j)
        except np.linalg.LinAlgError:
            continue
    return np.diag(np.sqrt(np.diag(C)))
