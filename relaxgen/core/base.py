"""Common driver shared by all population-based optimizers."""

from __future__ import annotations

import abc
from typing import Callable

import numpy as np
from numpy.typing import ArrayLike

from .bounds import normalize_bounds
from .log import LOGGER, setup_verbose
from .objective import Objective
from .result import OptimizeResult
from .rng import SeedType, make_rng, validate_seed
from .tracking import BestTracker
from .validation import check_int, check_verbose


class BaseOptimizer(abc.ABC):
    """Base class of the optimizers: hyperparameters in the constructor, problem in ``minimize``.

    Subclasses implement :meth:`_optimize`, which receives an internal objective that is always
    minimized and evaluates ``(n, d)`` matrices.

    Parameters
    ----------
    population_size : int
        Number of individuals per generation.
    generations : int
        Number of generations (>= 1).
    seed : int, numpy.random.Generator or None, default None
        Seed of the random generator. With an int, every run is reproducible.
    verbose : bool or int, default False
        ``True`` logs every 10 generations, an int ``N`` every ``N`` generations.
    """

    _min_population_size: int = 1

    def __init__(self, *, population_size: int, generations: int,
                 seed: SeedType = None, verbose: bool | int = False) -> None:
        self.population_size = check_int("population_size", population_size,
                                         min_value=self._min_population_size)
        self.generations = check_int("generations", generations, min_value=1)
        self.seed = validate_seed(seed)
        self._log_every = check_verbose(verbose)
        self.verbose = verbose

    def minimize(self, func: Callable, bounds: ArrayLike, *, vectorized: bool = False) -> OptimizeResult:
        """Minimize ``func`` within ``bounds``.

        Parameters
        ----------
        func : callable
            ``func(x) -> float`` with ``x`` of shape ``(d,)``; with ``vectorized=True``,
            ``func(X) -> ndarray`` with ``X`` of shape ``(n, d)`` and output of shape ``(n,)``.
        bounds : array_like
            Sequence of ``(low, high)`` pairs, one per variable.
        vectorized : bool, default False
            Whether ``func`` evaluates a whole population in one call.

        Returns
        -------
        OptimizeResult
        """
        return self._run(func, bounds, vectorized=vectorized, maximize=False)

    def maximize(self, func: Callable, bounds: ArrayLike, *, vectorized: bool = False) -> OptimizeResult:
        """Maximize ``func`` within ``bounds``. Same parameters as :meth:`minimize`."""
        return self._run(func, bounds, vectorized=vectorized, maximize=True)

    def _run(self, func: Callable, bounds: ArrayLike, *, vectorized: bool,
             maximize: bool) -> OptimizeResult:
        if not callable(func):
            raise TypeError("func must be callable")
        bounds = normalize_bounds(bounds)
        rng = make_rng(self.seed)
        objective = Objective(func, vectorized=vectorized, maximize=maximize)
        name = type(self).__name__
        tracker = BestTracker(objective, name=name, generations=self.generations,
                              log_every=self._log_every)
        if self._log_every:
            setup_verbose()
            LOGGER.info("%s: %s %d variables, population_size=%d, generations=%d", name,
                        "maximizing" if maximize else "minimizing", bounds.shape[0],
                        self.population_size, self.generations)

        self._optimize(objective, bounds, rng, tracker)

        fun = float(objective.to_user(tracker.f))
        success = bool(np.isfinite(fun))
        result = OptimizeResult(
            x=tracker.x.copy(),
            fun=fun,
            nfev=objective.nfev,
            nit=self.generations,
            history=np.asarray(objective.to_user(np.array(tracker.history, dtype=np.float64)),
                               dtype=np.float64),
            success=success,
            message=("Maximum number of generations reached." if success
                     else "No finite objective value was found."),
            algorithm=name,
        )
        if self._log_every:
            LOGGER.info("%s finished: fun = %.6g, nfev = %d", name, result.fun, result.nfev)
        return result

    @abc.abstractmethod
    def _optimize(self, objective: Objective, bounds: np.ndarray,
                  rng: np.random.Generator, tracker: BestTracker) -> None:
        """Run the evolutionary loop, calling ``tracker.update`` and ``tracker.record``."""

    def __repr__(self) -> str:
        params = ", ".join(f"{k}={v!r}" for k, v in vars(self).items() if not k.startswith("_"))
        return f"{type(self).__name__}({params})"
