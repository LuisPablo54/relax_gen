"""Quantum-inspired genetic algorithm."""

from __future__ import annotations

import numpy as np

from ..core.base import BaseOptimizer
from ..core.objective import Objective
from ..core.rng import SeedType
from ..core.tracking import BestTracker
from ..core.validation import check_float, check_int
from .genetic import decode_binary

_THETA_0 = np.pi / 4
_THETA_MIN = 0.05
_THETA_MAX = np.pi / 2 - 0.05


def observe(theta: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Collapse qubits with angles ``theta`` into bits, with ``P(bit = 1) = sin(theta)**2``.

    Parameters
    ----------
    theta : numpy.ndarray
        Qubit angles in ``[0, pi/2]``.
    rng : numpy.random.Generator
        Random generator.

    Returns
    -------
    numpy.ndarray
        Array of 0/1 (``uint8``) with the shape of ``theta``.
    """
    return (rng.random(theta.shape) < np.sin(theta) ** 2).astype(np.uint8)


class QuantumGeneticAlgorithm(BaseOptimizer):
    """Quantum-inspired genetic algorithm (QGA).

    Each bit is a qubit with angle ``theta`` (``P(1) = sin(theta)**2``). Qubits are rotated
    towards the best solution found so far and observed to produce binary individuals.

    Parameters
    ----------
    population_size : int, default 20
        Number of quantum individuals (>= 1).
    generations : int, default 100
        Maximum number of generations (>= 1).
    bits_per_variable : int, default 16
        Resolution of each variable, in ``[1, 52]``.
    rotation_angle : float, default 0.05 * pi
        Rotation step towards the best solution, in ``(0, pi/4]``.
    mutation_rate : float, default 0.01
        Per-qubit probability of being reset to equal superposition.
    seed : int, numpy.random.Generator or None, default None
        Random seed.
    verbose : bool or int, default False
        Log progress every 10 (``True``) or ``N`` generations.
    max_nfev, target, patience, tol
        Early-stopping criteria, see [`BaseOptimizer`][relaxgen.BaseOptimizer].

    Examples
    --------
    >>> import numpy as np
    >>> from relaxgen import QuantumGeneticAlgorithm
    >>> qga = QuantumGeneticAlgorithm(population_size=20, generations=200, seed=0)
    >>> res = qga.minimize(lambda x: np.sum(x**2), bounds=[(-5.12, 5.12)] * 3)
    >>> bool(res.fun < 1e-2)
    True
    """

    _min_population_size = 1

    def __init__(self, *, population_size: int = 20, generations: int = 100,
                 bits_per_variable: int = 16, rotation_angle: float = 0.05 * np.pi,
                 mutation_rate: float = 0.01, seed: SeedType = None,
                 verbose: bool | int = False, max_nfev: int | None = None,
                 target: float | None = None, patience: int | None = None,
                 tol: float = 0.0) -> None:
        super().__init__(population_size=population_size, generations=generations, seed=seed,
                         verbose=verbose, max_nfev=max_nfev, target=target, patience=patience, tol=tol)
        self.bits_per_variable = check_int("bits_per_variable", bits_per_variable,
                                           min_value=1, max_value=52)
        self.rotation_angle = check_float("rotation_angle", rotation_angle, low=0.0,
                                          high=np.pi / 4, low_inclusive=False)
        self.mutation_rate = check_float("mutation_rate", mutation_rate, low=0.0, high=1.0)

    def _optimize(self, objective: Objective, bounds: np.ndarray,
                  rng: np.random.Generator, tracker: BestTracker) -> None:
        N = self.population_size
        L = bounds.shape[0] * self.bits_per_variable
        theta = np.full((N, L), _THETA_0)
        bits = observe(theta, rng)
        best_bits = self._evaluate(bits, None, objective, bounds, tracker)
        if tracker.record(0):
            return

        for k in range(1, self.generations + 1):
            differs = bits != best_bits
            step = np.where(best_bits == 1, self.rotation_angle, -self.rotation_angle)
            theta = np.clip(theta + differs * step, _THETA_MIN, _THETA_MAX)
            theta[rng.random(theta.shape) < self.mutation_rate] = _THETA_0
            bits = observe(theta, rng)
            best_bits = self._evaluate(bits, best_bits, objective, bounds, tracker)
            if tracker.record(k):
                return

    def _evaluate(self, bits: np.ndarray, best_bits: np.ndarray | None, objective: Objective,
                  bounds: np.ndarray, tracker: BestTracker) -> np.ndarray | None:
        """Decode and evaluate ``bits``; return the bits of the best individual so far."""
        X = objective.transform(decode_binary(bits, bounds, self.bits_per_variable))
        tracker.update(X, *objective.evaluate(X))
        if tracker.index is not None:
            return bits[tracker.index].copy()
        return best_bits
