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
    """

    x: np.ndarray
    fun: float
    nfev: int
    nit: int
    history: np.ndarray
    success: bool
    message: str
    algorithm: str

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
            }
        width = max(len(k) for k in fields)
        return "\n".join(f"{k.rjust(width)}: {v}" for k, v in fields.items())
