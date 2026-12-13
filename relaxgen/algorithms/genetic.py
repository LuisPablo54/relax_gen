"""Binary-coded genetic algorithm."""

from __future__ import annotations

import numpy as np

from ..core.base import BaseOptimizer
from ..core.objective import Objective
from ..core.rng import SeedType
from ..core.tracking import BestTracker
from ..core.validation import check_choice, check_float, check_int

SELECTIONS = ("tournament", "ranking", "roulette")


def decode_binary(bits: np.ndarray, bounds: np.ndarray, bits_per_variable: int) -> np.ndarray:
    """Decode binary chromosomes into real vectors.

    Parameters
    ----------
    bits : numpy.ndarray
        Array of 0/1 of shape ``(n, d * bits_per_variable)``; each variable uses a contiguous
        segment, most significant bit first.
    bounds : numpy.ndarray
        Bounds of shape ``(d, 2)``.
    bits_per_variable : int
        Number of bits per variable.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(n, d)``; all-zeros maps to ``low`` and all-ones to ``high`` exactly.
    """
    bits = np.asarray(bits)
    bounds = np.asarray(bounds, dtype=np.float64)
    n, d, b = bits.shape[0], bounds.shape[0], bits_per_variable
    weights = np.left_shift(np.int64(1), np.arange(b - 1, -1, -1, dtype=np.int64))
    k = bits.reshape(n, d, b).astype(np.int64) @ weights
    k_max = (1 << b) - 1
    low, high = bounds[:, 0], bounds[:, 1]
    x = low + (high - low) * (k / k_max)
    return np.where(k == k_max, high, x)


class GeneticAlgorithm(BaseOptimizer):
    """Classical genetic algorithm with binary encoding.

    Each variable is encoded with ``bits_per_variable`` bits. One-point crossover, bit-flip
    mutation and elitism keep the population size constant.

    Parameters
    ----------
    population_size : int, default 50
        Number of individuals (>= 2).
    generations : int, default 100
        Number of generations (>= 1).
    bits_per_variable : int, default 16
        Resolution of each variable, in ``[1, 52]``.
    selection : {"tournament", "ranking", "roulette"}, default "tournament"
        Parent selection operator.
    tournament_size : int, default 3
        Tournament size, in ``[2, population_size]`` (only used with tournament selection).
    crossover_rate : float, default 0.9
        Probability of crossing each pair of parents.
    mutation_rate : float or None, default None
        Per-bit flip probability; ``None`` means ``1 / (d * bits_per_variable)``.
    elitism : int, default 1
        Number of best individuals copied unchanged to the next generation.
    seed : int, numpy.random.Generator or None, default None
        Random seed.
    verbose : bool or int, default False
        Log progress every 10 (``True``) or ``N`` generations.

    Examples
    --------
    >>> import numpy as np
    >>> from relaxgen import GeneticAlgorithm
    >>> ga = GeneticAlgorithm(population_size=60, generations=150, seed=0)
    >>> res = ga.minimize(lambda x: np.sum(x**2), bounds=[(-5.12, 5.12)] * 3)
    >>> bool(res.fun < 1e-2)
    True
    """

    _min_population_size = 2

    def __init__(self, *, population_size: int = 50, generations: int = 100,
                 bits_per_variable: int = 16, selection: str = "tournament",
                 tournament_size: int = 3, crossover_rate: float = 0.9,
                 mutation_rate: float | None = None, elitism: int = 1,
                 seed: SeedType = None, verbose: bool | int = False) -> None:
        super().__init__(population_size=population_size, generations=generations,
                         seed=seed, verbose=verbose)
        self.bits_per_variable = check_int("bits_per_variable", bits_per_variable,
                                           min_value=1, max_value=52)
        self.selection = check_choice("selection", selection, SELECTIONS)
        if self.selection == "tournament":
            tournament_size = check_int("tournament_size", tournament_size,
                                        min_value=2, max_value=self.population_size)
        self.tournament_size = tournament_size
        self.crossover_rate = check_float("crossover_rate", crossover_rate, low=0.0, high=1.0)
        self.mutation_rate = (None if mutation_rate is None
                              else check_float("mutation_rate", mutation_rate, low=0.0, high=1.0))
        self.elitism = check_int("elitism", elitism, min_value=0,
                                 max_value=self.population_size - 1)

    def _select(self, F: np.ndarray, m: int, rng: np.random.Generator) -> np.ndarray:
        N = F.shape[0]
        if self.selection == "tournament":
            winners = np.empty(m, dtype=np.intp)
            for p in range(m):
                candidates = rng.choice(N, self.tournament_size, replace=False)
                winners[p] = candidates[np.argmin(F[candidates])]
            return winners
        if self.selection == "ranking":
            order = np.argsort(F, kind="stable")
            p = np.empty(N)
            p[order] = N - np.arange(N)
            return rng.choice(N, m, p=p / p.sum())
        finite = np.isfinite(F)
        w = np.zeros(N)
        if finite.any():
            w[finite] = F[finite].max() - F[finite]
        total = w.sum()
        return rng.choice(N, m, p=w / total) if total > 0 else rng.choice(N, m)

    def _optimize(self, objective: Objective, bounds: np.ndarray,
                  rng: np.random.Generator, tracker: BestTracker) -> None:
        N, b = self.population_size, self.bits_per_variable
        L = bounds.shape[0] * b
        rate = 1.0 / L if self.mutation_rate is None else self.mutation_rate

        pop = rng.integers(0, 2, size=(N, L), dtype=np.uint8)
        X = decode_binary(pop, bounds, b)
        F = objective(X)
        tracker.update(X, F)
        tracker.record(0)

        n_off = N - self.elitism
        m = n_off + n_off % 2
        n_pairs = m // 2
        for k in range(1, self.generations + 1):
            elite = np.argsort(F, kind="stable")[: self.elitism]
            parents = pop[self._select(F, m, rng)]
            first, second = parents[0::2], parents[1::2]

            cross = rng.random(n_pairs) < self.crossover_rate
            if L > 1:
                cuts = rng.integers(1, L, size=n_pairs)
                swap = cross[:, None] & (np.arange(L) >= cuts[:, None])
            else:
                swap = np.zeros((n_pairs, L), dtype=bool)
            children = np.empty_like(parents)
            children[0::2] = np.where(swap, second, first)
            children[1::2] = np.where(swap, first, second)
            children = children[:n_off]
            children ^= (rng.random(children.shape) < rate).astype(np.uint8)

            X_child = decode_binary(children, bounds, b)
            F_child = objective(X_child)
            pop = np.concatenate([pop[elite], children])
            X = np.concatenate([X[elite], X_child])
            F = np.concatenate([F[elite], F_child])
            tracker.update(X, F)
            tracker.record(k)
