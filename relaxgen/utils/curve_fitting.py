"""Objective functions for curve fitting."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike


def polynomial(x: np.ndarray, params: np.ndarray) -> np.ndarray:
    """Return ``sum(params[i] * x**i)``."""
    params = np.asarray(params, dtype=np.float64)
    if params.size < 1:
        raise ValueError("polynomial requires at least 1 parameter")
    return np.polynomial.polynomial.polyval(np.asarray(x, dtype=np.float64), params)


def exponential(x: np.ndarray, params: np.ndarray) -> np.ndarray:
    """Return ``a * exp(b * x)`` with ``params = (a, b)``."""
    params = np.asarray(params, dtype=np.float64)
    if params.size != 2:
        raise ValueError(f"exponential requires exactly 2 parameters, got {params.size}")
    a, b = params
    return a * np.exp(b * np.asarray(x, dtype=np.float64))


def sine(x: np.ndarray, params: np.ndarray) -> np.ndarray:
    """Return ``a * sin(b * x + c)`` with ``params = (a, b, c)``."""
    params = np.asarray(params, dtype=np.float64)
    if params.size != 3:
        raise ValueError(f"sine requires exactly 3 parameters, got {params.size}")
    a, b, c = params
    return a * np.sin(b * np.asarray(x, dtype=np.float64) + c)


MODELS: dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
    "polynomial": polynomial,
    "exponential": exponential,
    "sine": sine,
}

METRICS: dict[str, Callable[[np.ndarray], float]] = {
    "mse": lambda r: float(np.mean(r**2)),
    "rmse": lambda r: float(np.sqrt(np.mean(r**2))),
    "mae": lambda r: float(np.mean(np.abs(r))),
}


def curve_fit_objective(model: str | Callable[[np.ndarray, np.ndarray], np.ndarray],
                        x: ArrayLike, y: ArrayLike, *,
                        metric: str = "mse") -> Callable[[np.ndarray], float]:
    """Build an objective ``f(params) -> error`` for fitting ``model`` to the data ``(x, y)``.

    Parameters
    ----------
    model : {"polynomial", "exponential", "sine"} or callable
        Model name or a callable ``model(x, params) -> y_pred``.
    x, y : array_like
        1-D data of equal length.
    metric : {"mse", "rmse", "mae"}, default "mse"
        Error metric to minimize.

    Returns
    -------
    callable
        Non-vectorized objective for [`minimize`][relaxgen.minimize].

    Examples
    --------
    >>> import numpy as np
    >>> from relaxgen import curve_fit_objective, minimize
    >>> x = np.linspace(-2, 2, 21)
    >>> f = curve_fit_objective("polynomial", x, 1 + 2 * x - x**2)
    >>> res = minimize(f, bounds=[(-5, 5)] * 3, seed=0)
    >>> bool(np.allclose(res.x, [1, 2, -1], atol=1e-2))
    True
    """
    if isinstance(model, str):
        if model not in MODELS:
            valid = ", ".join(repr(m) for m in MODELS)
            raise ValueError(f"Unknown model {model!r}. Valid models: {valid}")
        model_func = MODELS[model]
    elif callable(model):
        model_func = model
    else:
        raise TypeError("model must be a model name or a callable model(x, params)")
    if not isinstance(metric, str) or metric not in METRICS:
        valid = ", ".join(repr(m) for m in METRICS)
        raise ValueError(f"Unknown metric {metric!r}. Valid metrics: {valid}")
    error = METRICS[metric]

    try:
        x = np.array(x, dtype=np.float64)
        y = np.array(y, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("x and y must be 1-D arrays of real numbers") from exc
    if x.ndim != 1 or y.ndim != 1 or x.shape != y.shape or x.size < 1:
        raise ValueError("x and y must be 1-D arrays of the same length >= 1")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("x and y must contain only finite values")

    def objective(params: np.ndarray) -> float:
        with np.errstate(all="ignore"):
            y_pred = np.asarray(model_func(x, np.asarray(params, dtype=np.float64)),
                                dtype=np.float64)
            if not np.all(np.isfinite(y_pred)):
                return np.inf
            return error(y_pred - y)

    return objective
