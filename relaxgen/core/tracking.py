"""Best-so-far tracking, stopping criteria and callbacks."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from .log import LOGGER
from .objective import Objective
from .ranking import best_index
from .state import GenerationState, readonly

STOP_MESSAGES = {
    "max_generations": "Maximum number of generations reached.",
    "max_nfev": "Maximum number of function evaluations reached.",
    "target": "Target objective value reached.",
    "stagnation": "No improvement greater than tol in the last {patience} generations.",
    "callback": "Stopped by callback.",
}


def call_callback(callback: Callable[[Any], Any], state: Any) -> bool:
    """Call ``callback(state)``; ``True`` if it asks to stop (truthy return or ``StopIteration``)."""
    try:
        return bool(callback(state))
    except StopIteration:
        return True


def stagnated(history: list[float], violation_history: list[float] | None, generation: int,
              patience: int | None, tol: float) -> bool:
    """Whether the best value improved by at most ``tol`` in the last ``patience`` generations."""
    if patience is None or generation < patience:
        return False
    k_old = generation - patience
    if violation_history is not None and violation_history[-1] != violation_history[k_old]:
        return False
    f_old, f = history[k_old], history[-1]
    improvement = 0.0 if f_old == f else f_old - f
    return improvement <= tol


class BestTracker:
    """Keep the best solution found so far (internal scale), its history and the stop status.

    Parameters
    ----------
    objective : Objective
        Objective of the run, used to report values in the user's scale.
    name : str
        Algorithm name used in log messages.
    generations : int
        Total number of generations of the run.
    log_every : int
        Logging interval in generations; 0 disables logging.
    callback : callable or None, default None
        Called with a [`GenerationState`][relaxgen.core.GenerationState] after every generation; a truthy return stops.
    max_nfev : int or None, default None
        Evaluation budget.
    evals_per_generation : int, default 0
        Evaluations needed by one more generation (used with ``max_nfev``).
    target : float or None, default None
        Stop once a feasible best reaches this value (user scale).
    patience : int or None, default None
        Stop when the best improved by at most ``tol`` in this many generations.
    tol : float, default 0.0
        Absolute improvement tolerance used with ``patience``.
    """

    def __init__(self, objective: Objective, *, name: str, generations: int, log_every: int,
                 callback: Callable[[GenerationState], bool | None] | None = None,
                 max_nfev: int | None = None, evals_per_generation: int = 0,
                 target: float | None = None, patience: int | None = None, tol: float = 0.0) -> None:
        self.objective = objective
        self.name = name
        self.generations = generations
        self.log_every = log_every
        self.callback = callback
        self.max_nfev = max_nfev
        self.evals_per_generation = evals_per_generation
        self.target = target
        self.patience = patience
        self.tol = tol
        self.x: np.ndarray | None = None
        self.f: float = np.inf
        self.v: float = np.inf
        self.index: int | None = None
        self.history: list[float] = []
        self.violation_history: list[float] = []
        self.nit = 0
        self.status = "max_generations"
        self._population: tuple[np.ndarray, np.ndarray, np.ndarray | None] | None = None

    def update(self, X: np.ndarray, F: np.ndarray, V: np.ndarray | None = None) -> None:
        """Store the best of ``(X, F, V)`` if it beats the current best under Deb's rules.

        ``index`` is set to the row of ``X`` that was stored, or ``None`` when nothing changed.
        """
        self._population = (X, F, V)
        i = best_index(F, V)
        v = 0.0 if V is None else float(V[i])
        if self.x is None or v < self.v or (v == self.v and F[i] < self.f):
            self.x = np.array(X[i], dtype=np.float64)
            self.f = float(F[i])
            self.v = v
            self.index = i
        else:
            self.index = None

    def record(self, generation: int) -> bool:
        """Append the current best to the history; return ``True`` if the run must stop now."""
        self.history.append(self.f)
        self.violation_history.append(self.v)
        self.nit = generation
        if self.log_every and (generation % self.log_every == 0 or generation == self.generations):
            LOGGER.info("%s generation %d/%d: best = %.6g", self.name, generation,
                        self.generations, self.objective.to_user(self.f))
        if self.callback is not None and call_callback(self.callback, self._state(generation)):
            self.status = "callback"
            return True
        if self.target is not None and self.v == 0:
            fun = self.objective.to_user(self.f)
            if (fun <= self.target) if self.objective.sign > 0 else (fun >= self.target):
                self.status = "target"
                return True
        if stagnated(self.history, self.violation_history, generation, self.patience, self.tol):
            self.status = "stagnation"
            return True
        if (generation < self.generations and self.max_nfev is not None
                and self.objective.nfev + self.evals_per_generation > self.max_nfev):
            self.status = "max_nfev"
            return True
        return False

    def _state(self, generation: int) -> GenerationState:
        assert self._population is not None and self.x is not None
        X, F, V = self._population
        to_user = self.objective.to_user
        return GenerationState(
            generation=generation,
            x=readonly(self.x),
            fun=float(to_user(self.f)),
            constraint_violation=self.v,
            feasible=self.v == 0,
            nfev=self.objective.nfev,
            history=readonly(to_user(np.array(self.history))),
            population=readonly(X),
            population_fun=readonly(to_user(F)),
            population_violation=readonly(np.zeros(F.shape[0]) if V is None else V),
        )
