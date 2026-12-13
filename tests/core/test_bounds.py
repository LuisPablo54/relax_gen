import re

import numpy as np
import pytest

from benchmarks import sphere
from relaxgen import DifferentialEvolution
from relaxgen.core import normalize_bounds

SEQ = re.escape("bounds must be a sequence of (low, high) pairs")
EMPTY = re.escape("bounds must not be empty")
SHAPE = re.escape("bounds must have shape (d, 2)")
FINITE = re.escape("bounds must be finite")
ORDER = re.escape("each bound must satisfy low < high")


def test_list_of_pairs():
    b = normalize_bounds([(-1, 1), (0, 5)])
    assert b.dtype == np.float64
    assert b.shape == (2, 2)
    np.testing.assert_array_equal(b, [[-1, 1], [0, 5]])


def test_single_variable():
    assert normalize_bounds([(0, 1)]).shape == (1, 2)


def test_array_input_is_copied():
    arr = np.array([[0.0, 1.0], [2.0, 3.0]])
    b = normalize_bounds(arr)
    np.testing.assert_array_equal(b, arr)
    b[0, 0] = 99.0
    assert arr[0, 0] == 0.0
    assert b is not arr


def test_numpy_integer_values():
    b = normalize_bounds([(np.int64(0), np.int32(4))])
    assert b.dtype == np.float64


@pytest.mark.parametrize(
    "bounds, match",
    [
        (None, SEQ),
        ([(0, 1), (2,)], SEQ),
        ([("a", "b")], SEQ),
        ([], EMPTY),
        (np.empty((0, 2)), EMPTY),
        ((0, 1), SHAPE),
        (np.array([0.0, 1.0]), SHAPE),
        ([(0, 1, 2)], SHAPE),
        (np.zeros((2, 2, 2)), SHAPE),
        ([(0, np.inf)], FINITE),
        ([(np.nan, 1)], FINITE),
        ([(-np.inf, 0), (0, 1)], FINITE),
        ([(1, 1)], ORDER),
        ([(0, 1), (2, 1)], ORDER),
    ],
)
def test_invalid_bounds(bounds, match):
    with pytest.raises(ValueError, match=match):
        normalize_bounds(bounds)


def test_check_order_finite_before_low_high():
    with pytest.raises(ValueError, match=FINITE):
        normalize_bounds([(2, 1), (0, np.nan)])


def test_check_order_shape_before_finite():
    with pytest.raises(ValueError, match=SHAPE):
        normalize_bounds([(np.nan, 1, 2)])


def test_optimizer_validates_bounds():
    opt = DifferentialEvolution(population_size=5, generations=1, seed=0)
    with pytest.raises(ValueError, match=SHAPE):
        opt.minimize(sphere, (-5, 5))
    with pytest.raises(ValueError, match=ORDER):
        opt.minimize(sphere, [(5, -5)])


def test_per_variable_bounds_respected():
    bounds = [(-1, 0), (10, 20), (100, 101)]
    res = DifferentialEvolution(population_size=8, generations=5, seed=1).minimize(sphere, bounds)
    b = np.array(bounds, dtype=float)
    assert np.all(res.x >= b[:, 0]) and np.all(res.x <= b[:, 1])
