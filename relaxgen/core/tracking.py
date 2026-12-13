"""Best-so-far tracking and per-generation logging."""

from __future__ import annotations

import numpy as np

from .log import LOGGER
from .objective import Objective


class BestTracker:
    """Keep the best solution found so far (internal scale) and its history.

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
    """

    def __init__(self, objective: Objective, *, name: str, generations: int, log_every: int) -> None:
        self.objective = objective
        self.name = name
        self.generations = generations
        self.log_every = log_every
        self.x: np.ndarray | None = None
        self.f: float = np.inf
        self.index: int | None = None
        self.history: list[float] = []

    def update(self, X: np.ndarray, F: np.ndarray) -> None:
        """Replace the best if the best of ``(X, F)`` is strictly better (or none was stored).

        ``index`` is set to the row of ``X`` that was stored, or ``None`` when nothing changed.
        """
        i = int(np.argmin(F))
        if self.x is None or F[i] < self.f:
            self.x = np.array(X[i], dtype=np.float64)
            self.f = float(F[i])
            self.index = i
        else:
            self.index = None

    def record(self, generation: int) -> None:
        """Append the current best to the history and log it if due."""
        self.history.append(self.f)
        if self.log_every and (generation % self.log_every == 0 or generation == self.generations):
            LOGGER.info("%s generation %d/%d: best = %.6g", self.name, generation,
                        self.generations, self.objective.to_user(self.f))
