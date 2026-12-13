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
