"""Binary-coded genetic algorithm."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import numpy as np

from ..core.base import BaseOptimizer
from ..core.objective import Objective
from ..core.ranking import deb_fitness
from ..core.rng import SeedType
from ..core.tracking import BestTracker
from ..core.validation import check_choice, check_float, check_int

SELECTIONS = ("tournament", "ranking", "roulette")
CROSSOVERS = ("one_point", "two_point", "uniform")
MUTATIONS = ("bit_flip",)

SelectionFn = Callable[[np.ndarray, int, np.random.Generator], np.ndarray]
CrossoverFn = Callable[[np.ndarray, np.ndarray, np.random.Generator], tuple[np.ndarray, np.ndarray]]
MutationFn = Callable[[np.ndarray, float, np.random.Generator], np.ndarray]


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


def _operator(name: str, value: object, choices: tuple[str, ...], hint: str) -> str | Callable[..., Any]:
    if callable(value):
        return value
    if isinstance(value, str):
        return check_choice(name, value, choices)
    raise TypeError(f"{name} must be a str or a callable{hint}")


def _binary(value: object, shape: tuple[int, int]) -> np.ndarray | None:
    try:
        arr = np.asarray(value)
    except (TypeError, ValueError):
        return None
    if arr.shape != shape or arr.dtype.kind not in "biuf" or not np.all((arr == 0) | (arr == 1)):
        return None
    return arr.astype(np.uint8)


class GeneticAlgorithm(BaseOptimizer):
    """Classical genetic algorithm with binary encoding.

    Each variable is encoded with ``bits_per_variable`` bits. Selection, crossover and mutation
    operators are configurable (built-in names or callables) and elitism keeps the best
    individuals; the population size is constant.

    Parameters
    ----------
    population_size : int, default 50
        Number of individuals (>= 2).
    generations : int, default 100
        Maximum number of generations (>= 1).
    bits_per_variable : int, default 16
        Resolution of each variable, in ``[1, 52]``.
    selection : {"tournament", "ranking", "roulette"} or callable, default "tournament"
        Parent selection. A callable ``selection(fitness, n_parents, rng)`` receives the internal
        fitness (lower is better, constraints already folded in) and returns ``n_parents`` indices.
    tournament_size : int, default 3
        Tournament size, in ``[2, population_size]`` (only used with tournament selection).
    crossover_rate : float, default 0.9
        Probability of crossing each pair of parents.
    mutation_rate : float or None, default None
        Per-bit mutation probability; ``None`` means ``1 / (d * bits_per_variable)``.
    elitism : int, default 1
        Number of best individuals copied unchanged to the next generation.
    crossover : {"one_point", "two_point", "uniform"} or callable, default "one_point"
        Crossover operator. A callable ``crossover(parents_a, parents_b, rng)`` receives the
        ``(p, L)`` bit arrays of the pairs that cross and returns two ``(p, L)`` arrays of 0/1.
    mutation : {"bit_flip"} or callable, default "bit_flip"
        Mutation operator. A callable ``mutation(children, rate, rng)`` returns the mutated
        ``(n_children, L)`` array of 0/1.
    seed : int, numpy.random.Generator or None, default None
        Random seed.
    verbose : bool or int, default False
        Log progress every 10 (``True``) or ``N`` generations.
    max_nfev, target, patience, tol
        Early-stopping criteria, see [`BaseOptimizer`][relaxgen.BaseOptimizer].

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
                 bits_per_variable: int = 16, selection: str | SelectionFn = "tournament",
                 tournament_size: int = 3, crossover_rate: float = 0.9,
                 mutation_rate: float | None = None, elitism: int = 1,
                 crossover: str | CrossoverFn = "one_point", mutation: str | MutationFn = "bit_flip",
                 seed: SeedType = None, verbose: bool | int = False,
                 max_nfev: int | None = None, target: float | None = None,
                 patience: int | None = None, tol: float = 0.0) -> None:
        super().__init__(population_size=population_size, generations=generations, seed=seed,
                         verbose=verbose, max_nfev=max_nfev, target=target, patience=patience, tol=tol)
        self.bits_per_variable = check_int("bits_per_variable", bits_per_variable,
                                           min_value=1, max_value=52)
        self.selection = _operator("selection", selection, SELECTIONS, "")
        if self.selection == "tournament":
            tournament_size = check_int("tournament_size", tournament_size,
                                        min_value=2, max_value=self.population_size)
        self.tournament_size = tournament_size
        self.crossover_rate = check_float("crossover_rate", crossover_rate, low=0.0, high=1.0)
        self.mutation_rate = (None if mutation_rate is None
                              else check_float("mutation_rate", mutation_rate, low=0.0, high=1.0))
        self.elitism = check_int("elitism", elitism, min_value=0,
                                 max_value=self.population_size - 1)
        self.crossover = _operator("crossover", crossover, CROSSOVERS,
                                   "; use crossover_rate for the probability")
        self.mutation = _operator("mutation", mutation, MUTATIONS,
                                  "; use mutation_rate for the per-bit probability")

    def _evals_per_generation(self) -> int:
        return self.population_size - self.elitism

    def _select(self, S: np.ndarray, m: int, rng: np.random.Generator) -> np.ndarray:
        N = S.shape[0]
        if callable(self.selection):
            idx = np.asarray(self.selection(S.copy(), m, rng))
            if idx.shape != (m,) or idx.dtype.kind not in "iu" or np.any(idx < 0) or np.any(idx >= N):
                raise ValueError("selection callable must return n_parents integer indices "
                                 "in [0, population_size)")
            return idx
        if self.selection == "tournament":
            winners = np.empty(m, dtype=np.intp)
            for p in range(m):
                candidates = rng.choice(N, self.tournament_size, replace=False)
                winners[p] = candidates[np.argmin(S[candidates])]
            return winners
        if self.selection == "ranking":
            order = np.argsort(S, kind="stable")
            probs = np.empty(N)
            probs[order] = N - np.arange(N)
            return rng.choice(N, m, p=probs / probs.sum())
        finite = np.isfinite(S)
        w = np.zeros(N)
        if finite.any():
            w[finite] = S[finite].max() - S[finite]
        total = w.sum()
        return rng.choice(N, m, p=w / total) if total > 0 else rng.choice(N, m)

    def _cross(self, first: np.ndarray, second: np.ndarray, cross: np.ndarray,
               rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        n_pairs, L = first.shape
        if callable(self.crossover):
            a, b = first.copy(), second.copy()
            idx = np.flatnonzero(cross)
            if idx.size:
                out = self.crossover(first[idx].copy(), second[idx].copy(), rng)
                pair = out if isinstance(out, (tuple, list)) and len(out) == 2 else (None, None)
                new_a, new_b = (_binary(o, (idx.size, L)) for o in pair)
                if new_a is None or new_b is None:
                    raise ValueError("crossover callable must return two arrays of shape (p, L) "
                                     "with values 0/1")
                a[idx], b[idx] = new_a, new_b
            return a, b
        if self.crossover == "uniform":
            swap = cross[:, None] & (rng.random((n_pairs, L)) < 0.5)
        elif L == 1:
            swap = np.zeros((n_pairs, L), dtype=bool)
        elif self.crossover == "one_point":
            cuts = cast(np.ndarray, rng.integers(1, L, size=n_pairs))
            swap = cross[:, None] & (np.arange(L) >= cuts[:, None])
        else:
            cuts = np.sort(rng.integers(1, L, size=(n_pairs, 2)), axis=1)
            j = np.arange(L)
            swap = cross[:, None] & (j >= cuts[:, :1]) & (j < cuts[:, 1:])
        return np.where(swap, second, first), np.where(swap, first, second)

    def _mutate(self, children: np.ndarray, rate: float, rng: np.random.Generator) -> np.ndarray:
        if callable(self.mutation):
            out = _binary(self.mutation(children.copy(), rate, rng), children.shape)
            if out is None:
                raise ValueError("mutation callable must return an array of shape (n_off, L) "
                                 "with values 0/1")
            return out
        return children ^ (rng.random(children.shape) < rate).astype(np.uint8)

    def _optimize(self, objective: Objective, bounds: np.ndarray,
                  rng: np.random.Generator, tracker: BestTracker) -> None:
        N, b = self.population_size, self.bits_per_variable
        L = bounds.shape[0] * b
        rate = 1.0 / L if self.mutation_rate is None else self.mutation_rate

        pop = rng.integers(0, 2, size=(N, L), dtype=np.uint8)
        X = objective.transform(decode_binary(pop, bounds, b))
        F, V = objective.evaluate(X)
        tracker.update(X, F, V)
        if tracker.record(0):
            return

        n_off = N - self.elitism
        m = n_off + n_off % 2
        n_pairs = m // 2
        for k in range(1, self.generations + 1):
            S = deb_fitness(F, V)
            elite = np.argsort(S, kind="stable")[: self.elitism]
            parents = pop[self._select(S, m, rng)]
            cross = rng.random(n_pairs) < self.crossover_rate
            first, second = self._cross(parents[0::2], parents[1::2], cross, rng)
            children = np.empty_like(parents)
            children[0::2] = first
            children[1::2] = second
            children = self._mutate(children[:n_off], rate, rng)

            X_child = objective.transform(decode_binary(children, bounds, b))
            F_child, V_child = objective.evaluate(X_child)
            pop = np.concatenate([pop[elite], children])
            X = np.concatenate([X[elite], X_child])
            F = np.concatenate([F[elite], F_child])
            if V is not None:
                V = np.concatenate([V[elite], V_child])
            tracker.update(X, F, V)
            if tracker.record(k):
                return
