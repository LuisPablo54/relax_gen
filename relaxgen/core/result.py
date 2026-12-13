"""Optimization result container."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class OptimizeResult:
    """Result of an optimization run.

    Attributes
    ----------
    x : numpy.ndarray
        Best solution found, shape ``(d,)``.
    fun : float
        Objective value at ``x`` in the user's scale.
    nfev : int
        Number of evaluated individuals.
    nit : int
        Number of completed generations.
    history : numpy.ndarray
        Best-so-far objective value after each generation, shape ``(nit + 1,)``.
    success : bool
        Whether a finite objective value was found.
    message : str
        Description of the termination cause.
    algorithm : str
        Name of the optimizer class that produced the result.
    status : str
        Stop reason: ``"max_generations"``, ``"max_nfev"``, ``"target"``, ``"stagnation"``
        or ``"callback"``.
    constraint_violation : float
        Total constraint violation of ``x`` (0.0 when feasible).
    feasible : bool
        Whether ``x`` satisfies all constraints.
    violation_history : numpy.ndarray or None
        Constraint violation of the best solution after each generation.
    """

    x: np.ndarray
    fun: float
    nfev: int
    nit: int
    history: np.ndarray
    success: bool
    message: str
    algorithm: str
    status: str = "max_generations"
    constraint_violation: float = 0.0
    feasible: bool = True
    violation_history: np.ndarray | None = None

    def __repr__(self) -> str:
        with np.printoptions(precision=6, threshold=10, edgeitems=3):
            fields = {
                "x": np.array2string(np.asarray(self.x), separator=" "),
                "fun": repr(self.fun),
                "nfev": repr(self.nfev),
                "nit": repr(self.nit),
                "history": f"array(shape={np.shape(self.history)})",
                "success": repr(self.success),
                "message": repr(self.message),
                "algorithm": repr(self.algorithm),
                "status": repr(self.status),
                "constraint_violation": repr(self.constraint_violation),
                "feasible": repr(self.feasible),
            }
        width = max(len(k) for k in fields)
        return "\n".join(f"{k.rjust(width)}: {v}" for k, v in fields.items())
