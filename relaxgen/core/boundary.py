"""Repair of candidates that fall outside the bounds."""

from __future__ import annotations

import numpy as np

BOUNDARY_MODES = ("clip", "reflect", "random")


def apply_boundary(X: np.ndarray, bounds: np.ndarray, mode: str,
                   rng: np.random.Generator) -> np.ndarray:
    """Bring the rows of ``X`` back inside ``bounds``.

    Parameters
    ----------
    X : numpy.ndarray
        Candidates, shape ``(n, d)``.
    bounds : numpy.ndarray
        Bounds, shape ``(d, 2)``.
    mode : {"clip", "reflect", "random"}
        ``"clip"`` projects onto the bounds, ``"reflect"`` mirrors periodically at the bounds
        and ``"random"`` resamples out-of-bounds values uniformly. Only ``"random"`` uses ``rng``.
    rng : numpy.random.Generator
        Random generator.

    Returns
    -------
    numpy.ndarray
        Repaired candidates, shape ``(n, d)``.
    """
    low, high = bounds[:, 0], bounds[:, 1]
    if mode == "clip":
        return np.clip(X, low, high)
    if mode == "reflect":
        width = high - low
        y = np.mod(X - low, 2 * width)
        y = np.where(y > width, 2 * width - y, y)
        return low + y
    if mode == "random":
        R = rng.uniform(low, high, size=X.shape)
        return np.where((X < low) | (X > high), R, X)
    raise ValueError(f"boundary must be one of {', '.join(map(repr, BOUNDARY_MODES))}, got {mode!r}")
