"""Shortcut functions ``minimize`` and ``maximize``."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from numpy.typing import ArrayLike

from .algorithms.differential_evolution import DifferentialEvolution
from .algorithms.eda import EDA
from .algorithms.genetic import GeneticAlgorithm
from .algorithms.quantum import QuantumGeneticAlgorithm
from .core.base import BaseOptimizer
from .core.result import OptimizeResult
from .core.rng import SeedType
from .core.state import GenerationState

Constraints = Callable[..., Any] | Sequence[Callable[..., Any]] | None
Callback = Callable[[GenerationState], bool | None] | None

METHODS: dict[str, type[BaseOptimizer]] = {
    "de": DifferentialEvolution,
    "eda": EDA,
    "ga": GeneticAlgorithm,
    "qga": QuantumGeneticAlgorithm,
}


def _make_optimizer(method: str, seed: SeedType, verbose: bool | int,
                    options: dict[str, Any]) -> BaseOptimizer:
    if not isinstance(method, str):
        raise TypeError(f"method must be a str, got {type(method).__name__}")
    key = method.lower()
    if key not in METHODS:
        valid = ", ".join(repr(m) for m in METHODS)
        raise ValueError(f"Unknown method '{method}'. Valid methods: {valid}")
    return METHODS[key](seed=seed, verbose=verbose, **options)


def minimize(func: Callable[..., Any], bounds: ArrayLike, method: str = "de", *, vectorized: bool = False,
             seed: SeedType = None, verbose: bool | int = False, constraints: Constraints = None,
             eq_constraints: Constraints = None, eq_tol: float = 1e-4,
             integrality: ArrayLike | None = None, callback: Callback = None,
             **options: Any) -> OptimizeResult:
    """Minimize ``func`` within ``bounds`` with a bio-inspired algorithm.

    Parameters
    ----------
    func : callable
        ``func(x) -> float`` with ``x`` of shape ``(d,)``; with ``vectorized=True``,
        ``func(X)`` receives ``(n, d)`` and returns shape ``(n,)``.
    bounds : array_like
        Sequence of ``(low, high)`` pairs, one per variable.
    method : {"de", "eda", "ga", "qga"}, default "de"
        Algorithm: differential evolution, EDA (BUMDA), binary genetic algorithm or
        quantum-inspired genetic algorithm.
    vectorized : bool, default False
        Whether ``func`` evaluates a whole population in one call.
    seed : int, numpy.random.Generator or None, default None
        Random seed.
    verbose : bool or int, default False
        Log progress every 10 (``True``) or ``N`` generations.
    constraints : callable or sequence of callable, optional
        Inequality constraints ``g(x) <= 0``; each may return a scalar or a 1-D array
        (an empty array adds no violation).
    eq_constraints, eq_tol, integrality, callback
        Problem options, see [`BaseOptimizer.minimize`][relaxgen.BaseOptimizer.minimize].
    **options
        Hyperparameters of the chosen algorithm class (e.g. ``population_size``,
        ``max_nfev``, ``strategy``).

    Returns
    -------
    OptimizeResult

    Examples
    --------
    >>> import numpy as np
    >>> from relaxgen import minimize
    >>> res = minimize(lambda x: np.sum(x**2), bounds=[(-5, 5)] * 3, seed=42)
    >>> bool(res.fun < 1e-6)
    True
    """
    optimizer = _make_optimizer(method, seed, verbose, options)
    return optimizer.minimize(func, bounds, vectorized=vectorized, constraints=constraints,
                              eq_constraints=eq_constraints, eq_tol=eq_tol,
                              integrality=integrality, callback=callback)


def maximize(func: Callable[..., Any], bounds: ArrayLike, method: str = "de", *, vectorized: bool = False,
             seed: SeedType = None, verbose: bool | int = False, constraints: Constraints = None,
             eq_constraints: Constraints = None, eq_tol: float = 1e-4,
             integrality: ArrayLike | None = None, callback: Callback = None,
             **options: Any) -> OptimizeResult:
    """Maximize ``func`` within ``bounds``. Same parameters as [`minimize`][relaxgen.minimize].

    Examples
    --------
    >>> import numpy as np
    >>> from relaxgen import maximize
    >>> res = maximize(lambda x: -np.sum((x - 1) ** 2), bounds=[(-5, 5)] * 2, seed=0)
    >>> bool(np.allclose(res.x, 1, atol=1e-3))
    True
    """
    optimizer = _make_optimizer(method, seed, verbose, options)
    return optimizer.maximize(func, bounds, vectorized=vectorized, constraints=constraints,
                              eq_constraints=eq_constraints, eq_tol=eq_tol,
                              integrality=integrality, callback=callback)
