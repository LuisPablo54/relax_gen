"""Normalization of variable bounds."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def normalize_bounds(bounds: ArrayLike) -> np.ndarray:
    """Convert ``bounds`` into a float64 array of shape ``(d, 2)``.

    Parameters
    ----------
    bounds : array_like
        Sequence of ``(low, high)`` pairs, one per variable.

    Returns
    -------
    numpy.ndarray
        New array of shape ``(d, 2)``.

    Raises
    ------
    ValueError
        If the bounds are malformed, empty, non-finite or have ``low >= high``.
    """
    try:
        raw = np.array(bounds)
    except (TypeError, ValueError) as exc:
        raise ValueError("bounds must be a sequence of (low, high) pairs") from exc
    if raw.dtype.kind not in "biuf":
        raise ValueError("bounds must be a sequence of (low, high) pairs")
    arr = raw.astype(np.float64)
    if arr.size == 0:
        raise ValueError("bounds must not be empty")
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"bounds must have shape (d, 2), got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("bounds must be finite")
    if np.any(arr[:, 0] >= arr[:, 1]):
        raise ValueError("each bound must satisfy low < high")
    return arr


def normalize_integrality(integrality: ArrayLike | None, bounds: np.ndarray) -> np.ndarray | None:
    """Validate the integer-variable mask.

    Parameters
    ----------
    integrality : array_like or None
        1-D sequence of ``d`` booleans (or 0/1); ``True`` marks an integer variable.
    bounds : numpy.ndarray
        Normalized bounds of shape ``(d, 2)``.

    Returns
    -------
    numpy.ndarray or None
        Boolean mask, or ``None`` when no variable is integer.

    Raises
    ------
    ValueError
        If the mask is malformed or an integer variable has no integer value within its bounds.
    """
    if integrality is None:
        return None
    error = "integrality must be a 1-D sequence of d booleans"
    try:
        arr = np.asarray(integrality)
    except (TypeError, ValueError) as exc:
        raise ValueError(error) from exc
    d = bounds.shape[0]
    if arr.ndim != 1 or arr.shape[0] != d or arr.dtype.kind not in "biu":
        raise ValueError(error)
    if arr.dtype.kind != "b" and not np.all((arr == 0) | (arr == 1)):
        raise ValueError(error)
    mask = arr.astype(bool)
    if not mask.any():
        return None
    for j in np.flatnonzero(mask):
        if np.ceil(bounds[j, 0]) > np.floor(bounds[j, 1]):
            raise ValueError(f"integer variable {j} has no integer value within its bounds")
    return mask
