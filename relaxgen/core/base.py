"""Common driver shared by all population-based optimizers."""

from __future__ import annotations

import abc
import math
from collections.abc import Callable, Sequence
from typing import Any, cast

import numpy as np
from numpy.typing import ArrayLike

from .bounds import normalize_bounds, normalize_integrality
from .log import LOGGER, setup_verbose
from .objective import Objective, normalize_constraints
from .result import OptimizeResult
from .rng import SeedType, make_rng, validate_seed
from .state import GenerationState
from .tracking import STOP_MESSAGES, BestTracker
from .validation import check_float, check_int, check_stopping, check_verbose

Constraints = Callable[..., Any] | Sequence[Callable[..., Any]] | None
Callback = Callable[[GenerationState], bool | None] | None


class BaseOptimizer(abc.ABC):
    """Base class of the optimizers: hyperparameters in the constructor, problem in ``minimize``.

    Subclasses implement ``_optimize``, which receives an internal objective that is always
    minimized and evaluates ``(n, d)`` matrices.

    Parameters
    ----------
    population_size : int
        Number of individuals per generation.
    generations : int
        Maximum number of generations (>= 1).
    seed : int, numpy.random.Generator or None, default None
        Seed of the random generator. With an int, every run is reproducible.
    verbose : bool or int, default False
        ``True`` logs every 10 generations, an int ``N`` every ``N`` generations.
    max_nfev : int or None, default None
        Stop before a generation that would exceed this number of evaluations.
    target : float or None, default None
        Stop once a feasible solution reaches this objective value (``<=`` when minimizing,
        ``>=`` when maximizing).
    patience : int or None, default None
        Stop when the best value improved by at most ``tol`` in the last ``patience`` generations.
    tol : float, default 0.0
        Absolute improvement tolerance used with ``patience``.
    """

    _min_population_size: int = 1

    def __init__(self, *, population_size: int, generations: int,
                 seed: SeedType = None, verbose: bool | int = False,
                 max_nfev: int | None = None, target: float | None = None,
                 patience: int | None = None, tol: float = 0.0) -> None:
        self.population_size = check_int("population_size", population_size,
                                         min_value=self._min_population_size)
        self.generations = check_int("generations", generations, min_value=1)
        self.seed = validate_seed(seed)
        self._log_every = check_verbose(verbose)
        self.verbose = verbose
        self.max_nfev = (None if max_nfev is None
                         else check_int("max_nfev", max_nfev, min_value=self.population_size))
        self.target, self.patience, self.tol = check_stopping(target=target, patience=patience, tol=tol)

    def minimize(self, func: Callable[..., Any], bounds: ArrayLike, *, vectorized: bool = False,
                 constraints: Constraints = None, eq_constraints: Constraints = None,
                 eq_tol: float = 1e-4, integrality: ArrayLike | None = None,
                 callback: Callback = None) -> OptimizeResult:
        """Minimize ``func`` within ``bounds``.

        Parameters
        ----------
        func : callable
            ``func(x) -> float`` with ``x`` of shape ``(d,)``; with ``vectorized=True``,
            ``func(X) -> ndarray`` with ``X`` of shape ``(n, d)`` and output of shape ``(n,)``.
        bounds : array_like
            Sequence of ``(low, high)`` pairs, one per variable.
        vectorized : bool, default False
            Whether ``func`` (and the constraints) evaluate a whole population in one call.
        constraints : callable or sequence of callable, optional
            Inequality constraints ``g(x) <= 0``; each may return a scalar or a 1-D array
            (an empty array adds no violation).
        eq_constraints : callable or sequence of callable, optional
            Equality constraints ``h(x) == 0``, satisfied when ``|h(x)| <= eq_tol``.
        eq_tol : float, default 1e-4
            Tolerance of the equality constraints.
        integrality : array_like of bool, optional
            ``True`` for integer variables; they are rounded within their bounds.
        callback : callable, optional
            ``callback(state)`` called after every generation with a
            [`GenerationState`][relaxgen.core.GenerationState]; returning ``True`` stops the run.

        Returns
        -------
        OptimizeResult

        Notes
        -----
        Constraints are handled with Deb's feasibility rules: feasible solutions beat infeasible
        ones and infeasible ones are compared by their total violation (in the units of the
        constraints, so normalize constraints with very different scales).
        """
        return self._run(func, bounds, maximize=False, vectorized=vectorized, constraints=constraints,
                         eq_constraints=eq_constraints, eq_tol=eq_tol, integrality=integrality,
                         callback=callback)

    def maximize(self, func: Callable[..., Any], bounds: ArrayLike, *, vectorized: bool = False,
                 constraints: Constraints = None, eq_constraints: Constraints = None,
                 eq_tol: float = 1e-4, integrality: ArrayLike | None = None,
                 callback: Callback = None) -> OptimizeResult:
        """Maximize ``func`` within ``bounds``. Same parameters as [`minimize`][relaxgen.BaseOptimizer.minimize]."""
        return self._run(func, bounds, maximize=True, vectorized=vectorized, constraints=constraints,
                         eq_constraints=eq_constraints, eq_tol=eq_tol, integrality=integrality,
                         callback=callback)

    def _evals_per_generation(self) -> int:
        """Number of evaluations performed by one generation."""
        return self.population_size

    def _run(self, func: Callable[..., Any], bounds: ArrayLike, *, maximize: bool, vectorized: bool,
             constraints: Constraints, eq_constraints: Constraints, eq_tol: float,
             integrality: ArrayLike | None, callback: Callback) -> OptimizeResult:
        if not callable(func):
            raise TypeError("func must be callable")
        bounds = normalize_bounds(bounds)
        constraints = normalize_constraints(constraints, "constraints")
        eq_constraints = normalize_constraints(eq_constraints, "eq_constraints")
        eq_tol = check_float("eq_tol", eq_tol, low=0.0)
        if not math.isfinite(eq_tol):
            raise ValueError(f"eq_tol must be finite, got {eq_tol}")
        integrality = normalize_integrality(integrality, bounds)
        if callback is not None and not callable(callback):
            raise TypeError("callback must be callable")

        rng = make_rng(self.seed)
        objective = Objective(func, vectorized=vectorized, maximize=maximize, constraints=constraints,
                              eq_constraints=eq_constraints, eq_tol=eq_tol, integrality=integrality,
                              bounds=bounds)
        name = type(self).__name__
        tracker = BestTracker(objective, name=name, generations=self.generations,
                              log_every=self._log_every, callback=callback, max_nfev=self.max_nfev,
                              evals_per_generation=self._evals_per_generation(), target=self.target,
                              patience=self.patience, tol=self.tol)
        if self._log_every:
            setup_verbose()
            LOGGER.info("%s: %s %d variables, population_size=%d, generations=%d", name,
                        "maximizing" if maximize else "minimizing", bounds.shape[0],
                        self.population_size, self.generations)

        self._optimize(objective, bounds, rng, tracker)

        fun = float(objective.to_user(tracker.f))
        feasible = tracker.v == 0
        if not np.isfinite(fun):
            message = "No finite objective value was found."
        elif not feasible:
            message = "No feasible solution was found."
        else:
            message = STOP_MESSAGES[tracker.status].format(patience=self.patience)
        result = OptimizeResult(
            x=cast(np.ndarray, tracker.x).copy(),
            fun=fun,
            nfev=objective.nfev,
            nit=tracker.nit,
            history=np.asarray(objective.to_user(np.array(tracker.history, dtype=np.float64)),
                               dtype=np.float64),
            success=bool(np.isfinite(fun) and feasible),
            message=message,
            algorithm=name,
            status=tracker.status,
            constraint_violation=float(tracker.v),
            feasible=bool(feasible),
            violation_history=np.array(tracker.violation_history, dtype=np.float64),
        )
        if self._log_every:
            LOGGER.info("%s finished after %d generations (%s): fun = %.6g, nfev = %d", name,
                        result.nit, result.status, result.fun, result.nfev)
        return result

    @abc.abstractmethod
    def _optimize(self, objective: Objective, bounds: np.ndarray,
                  rng: np.random.Generator, tracker: BestTracker) -> None:
        """Run the evolutionary loop; stop as soon as ``tracker.record`` returns ``True``."""

    def __repr__(self) -> str:
        params = ", ".join(f"{k}={v!r}" for k, v in vars(self).items() if not k.startswith("_"))
        return f"{type(self).__name__}({params})"
