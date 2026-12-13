"""Wrapper that turns a user function into an internal, minimized, batched objective."""

from __future__ import annotations

from typing import Callable

import numpy as np

_SCALAR_ERROR = "objective function must return a real scalar"


class Objective:
    """Batched objective in internal scale (always minimized).

    Parameters
    ----------
    func : callable
        ``func(x) -> float`` with ``x`` of shape ``(d,)``, or ``func(X) -> (n,)`` if ``vectorized``.
    vectorized : bool, default False
        Whether ``func`` evaluates a whole ``(n, d)`` population in one call.
    maximize : bool, default False
        Whether the user's problem is a maximization.

    Notes
    -----
    Non-finite user values (NaN, +inf, -inf) become ``+inf`` internally, the worst possible value.
    """

    def __init__(self, func: Callable, *, vectorized: bool = False, maximize: bool = False) -> None:
        self.func = func
        self.vectorized = bool(vectorized)
        self.sign = -1.0 if maximize else 1.0
        self.nfev = 0

    def __call__(self, X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        if self.vectorized:
            out = self.func(X.copy())
            if np.iscomplexobj(out):
                raise TypeError("vectorized objective must return real values")
            values = np.asarray(out, dtype=float)
            if values.shape != (n,):
                raise ValueError(
                    f"vectorized objective must return an array of shape (n,), got shape {values.shape}"
                )
        else:
            values = np.array([self._scalar(self.func(X[i].copy())) for i in range(n)], dtype=float)
        self.nfev += n
        internal = self.sign * values
        internal[~np.isfinite(internal)] = np.inf
        return internal

    @staticmethod
    def _scalar(r: object) -> float:
        if r is None or np.iscomplexobj(r):
            raise TypeError(_SCALAR_ERROR)
        try:
            arr = np.asarray(r, dtype=float)
        except (TypeError, ValueError) as exc:
            raise TypeError(_SCALAR_ERROR) from exc
        if arr.size != 1:
            raise TypeError(_SCALAR_ERROR)
        return float(arr.reshape(()))

    def to_user(self, value: float | np.ndarray) -> float | np.ndarray:
        """Convert an internal value (or array) back to the user's scale."""
        return self.sign * value
