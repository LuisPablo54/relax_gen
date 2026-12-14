"""Validation helpers for hyperparameters."""

from __future__ import annotations

import math
import numbers
from collections.abc import Sequence
from typing import Any

import numpy as np


def check_int(name: str, value: Any, *, min_value: int | None = None,
              max_value: int | None = None) -> int:
    """Validate an integer in ``[min_value, max_value]`` (bool and float are rejected)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    value = int(value)
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value}")
    return value


def check_float(name: str, value: Any, *, low: float | None = None, high: float | None = None,
                low_inclusive: bool = True, high_inclusive: bool = True) -> float:
    """Validate a real number within the given (optionally open) interval."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    value = float(value)
    if math.isnan(value):
        raise ValueError(f"{name} must not be NaN")
    lo_ok = low is None or (value >= low if low_inclusive else value > low)
    hi_ok = high is None or (value <= high if high_inclusive else value < high)
    if not (lo_ok and hi_ok):
        left = "(-inf" if low is None else f"{'[' if low_inclusive else '('}{low}"
        right = "inf)" if high is None else f"{high}{']' if high_inclusive else ')'}"
        raise ValueError(f"{name} must be in {left}, {right}, got {value}")
    return value


def check_choice(name: str, value: Any, choices: Sequence[str]) -> str:
    """Validate that ``value`` is one of the strings in ``choices``."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    if value not in choices:
        valid = ", ".join(repr(c) for c in choices)
        raise ValueError(f"{name} must be one of {valid}, got {value!r}")
    return value


def check_verbose(value: Any) -> int:
    """Return the logging interval in generations (0 means silent)."""
    if isinstance(value, (bool, np.bool_)):
        return 10 if value else 0
    if not isinstance(value, (int, np.integer)):
        raise TypeError(f"verbose must be a bool or an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"verbose must be >= 0, got {value}")
    return int(value)


def check_finite_float(name: str, value: Any, *, low: float | None = None) -> float:
    """Validate a finite real number, optionally ``>= low``."""
    value = check_float(name, value, low=low)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")
    return value


def check_stopping(*, target: Any, patience: Any, tol: Any) -> tuple[float | None, int | None, float]:
    """Validate the early-stopping parameters ``target``, ``patience`` and ``tol``."""
    target = None if target is None else check_finite_float("target", target)
    patience = None if patience is None else check_int("patience", patience, min_value=1)
    tol = check_finite_float("tol", tol, low=0.0)
    return target, patience, tol
