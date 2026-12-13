"""Seed validation and random generator creation."""

from __future__ import annotations

import numpy as np

SeedType = int | np.integer | np.random.Generator | None


def validate_seed(seed: SeedType) -> SeedType:
    """Validate ``seed`` and return it unchanged.

    Raises
    ------
    TypeError
        If ``seed`` is not None, a non-negative int or a ``numpy.random.Generator``.
    ValueError
        If ``seed`` is a negative int.
    """
    if seed is None or isinstance(seed, np.random.Generator):
        return seed
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise TypeError("seed must be None, a non-negative int or a numpy.random.Generator")
    if seed < 0:
        raise ValueError(f"seed must be a non-negative int, got {seed}")
    return seed


def make_rng(seed: SeedType) -> np.random.Generator:
    """Return ``numpy.random.default_rng(seed)`` (a Generator is returned as is)."""
    return np.random.default_rng(seed)
