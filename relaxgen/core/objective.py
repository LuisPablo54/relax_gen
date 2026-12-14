"""Wrapper that turns a user function into an internal, minimized, batched objective."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, cast

import numpy as np

_SCALAR_ERROR = "objective function must return a real scalar"
_CONSTRAINT_ERROR = "constraint function must return real values"


def normalize_constraints(value: Callable[..., Any] | Sequence[Callable[..., Any]] | None,
                          name: str) -> tuple[Callable[..., Any], ...]:
    """Return the constraints as a tuple of callables (``None`` gives an empty tuple).

    Raises
    ------
    TypeError
        If ``value`` is neither a callable nor a list/tuple of callables.
    """
    if value is None:
        return ()
    if callable(value):
        return (value,)
    if isinstance(value, (list, tuple)) and all(callable(c) for c in value):
        return tuple(value)
    raise TypeError(f"{name} must be a callable or a sequence of callables")


class Objective:
    """Batched objective in internal scale (always minimized), with optional constraints.

    Parameters
    ----------
    func : callable
        ``func(x) -> float`` with ``x`` of shape ``(d,)``, or ``func(X) -> (n,)`` if ``vectorized``.
    vectorized : bool, default False
        Whether ``func`` and the constraints evaluate a whole ``(n, d)`` population in one call.
    maximize : bool, default False
        Whether the user's problem is a maximization.
    constraints : tuple of callable, default ()
        Inequality constraints, feasible when ``g(x) <= 0``.
    eq_constraints : tuple of callable, default ()
        Equality constraints, feasible when ``|h(x)| <= eq_tol``.
    eq_tol : float, default 1e-4
        Tolerance of the equality constraints.
    integrality : numpy.ndarray or None, default None
        Boolean mask of integer variables (requires ``bounds``).
    bounds : numpy.ndarray or None, default None
        Bounds of shape ``(d, 2)``, used to round integer variables.

    Notes
    -----
    Non-finite user values (NaN, +inf, -inf) become ``+inf`` internally, the worst possible value.
    """

    def __init__(self, func: Callable[..., Any], *, vectorized: bool = False, maximize: bool = False,
                 constraints: tuple[Callable[..., Any], ...] = (), eq_constraints: tuple[Callable[..., Any], ...] = (),
                 eq_tol: float = 1e-4, integrality: np.ndarray | None = None,
                 bounds: np.ndarray | None = None) -> None:
        self.func = func
        self.vectorized = bool(vectorized)
        self.sign = -1.0 if maximize else 1.0
        self.nfev = 0
        self.constraints = tuple(constraints)
        self.eq_constraints = tuple(eq_constraints)
        self.eq_tol = float(eq_tol)
        self.has_constraints = len(self.constraints) + len(self.eq_constraints) > 0
        self.integrality = integrality
        if integrality is not None:
            idx = np.flatnonzero(integrality)
            int_bounds = cast(np.ndarray, bounds)
            self._int_idx = idx
            self._int_low = np.ceil(int_bounds[idx, 0])
            self._int_high = np.floor(int_bounds[idx, 1])

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Round integer variables (half to even) within their bounds; ``X`` itself if none."""
        if self.integrality is None:
            return X
        X = X.copy()
        X[:, self._int_idx] = np.clip(np.rint(X[:, self._int_idx]), self._int_low, self._int_high)
        return X

    def evaluate(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """Return internal objective values ``F`` and total violations ``V`` (``None`` without constraints)."""
        F = self._objective(X)
        if not self.has_constraints:
            return F, None
        V = np.zeros(X.shape[0])
        for g in self.constraints:
            V += self._violation(self._constraint_values(g, X), equality=False)
        for h in self.eq_constraints:
            V += self._violation(self._constraint_values(h, X), equality=True)
        return F, V

    def _violation(self, values: list[np.ndarray] | np.ndarray, *, equality: bool) -> np.ndarray:
        if isinstance(values, list):
            return np.array([self._violation(v[None, :], equality=equality)[0] for v in values])
        with np.errstate(invalid="ignore", over="ignore"):
            excess = np.abs(values) - self.eq_tol if equality else values
            total = np.maximum(0.0, excess).sum(axis=1)
        total[~np.all(np.isfinite(values), axis=1)] = np.inf
        return total

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return self.evaluate(X)[0]

    def _objective(self, X: np.ndarray) -> np.ndarray:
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

    def _constraint_values(self, g: Callable[..., Any], X: np.ndarray) -> list[np.ndarray] | np.ndarray:
        n = X.shape[0]
        if not self.vectorized:
            rows = [self._real_values(g(X[i].copy())) for i in range(n)]
            return np.stack(rows) if len({r.size for r in rows}) == 1 else rows
        out = g(X.copy())
        if out is None or np.iscomplexobj(out):
            raise TypeError(_CONSTRAINT_ERROR)
        values = np.asarray(out, dtype=float)
        if values.shape == (n,):
            return values[:, None]
        if values.ndim == 2 and values.shape[0] == n:
            return values
        raise ValueError("vectorized constraint must return an array of shape (n,) or (n, m), "
                         f"got shape {values.shape}")

    @staticmethod
    def _real_values(r: object) -> np.ndarray:
        if r is None or np.iscomplexobj(r):
            raise TypeError(_CONSTRAINT_ERROR)
        try:
            return np.asarray(r, dtype=float).ravel()
        except (TypeError, ValueError) as exc:
            raise TypeError(_CONSTRAINT_ERROR) from exc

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
