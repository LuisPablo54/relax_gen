import re

import numpy as np
import pytest

from benchmarks import sphere
from relaxgen.api import METHODS
from relaxgen.core import Objective, normalize_integrality

INTEGRALITY_MSG = re.escape("integrality must be a 1-D sequence of d booleans")
METHOD_NAMES = sorted(METHODS)

SMALL = {
    "de": {"population_size": 10, "generations": 10},
    "eda": {"population_size": 10, "generations": 10},
    "ga": {"population_size": 10, "generations": 10, "bits_per_variable": 10},
    "qga": {"population_size": 8, "generations": 10, "bits_per_variable": 10},
}


def make(method, **kw):
    return METHODS[method](seed=0, **{**SMALL[method], **kw})


def shifted(x):
    return float((x[0] - 2.6) ** 2 + (x[1] + 1.4) ** 2 + (x[2] - 0.3) ** 2)


B3 = np.array([[-5.0, 5.0]] * 3)


# ---------------------------------------------------------------- normalize_integrality


def test_normalize_none_and_all_false():
    assert normalize_integrality(None, B3) is None
    assert normalize_integrality([False, False, False], B3) is None
    assert normalize_integrality(np.zeros(3, dtype=int), B3) is None


@pytest.mark.parametrize("value", [[True, False, True], [1, 0, 1], np.array([1, 0, 1], dtype=np.int64)])
def test_normalize_valid(value):
    out = normalize_integrality(value, B3)
    np.testing.assert_array_equal(out.astype(bool), [True, False, True])
    assert out.shape == (3,)


@pytest.mark.parametrize("value", [[True, False], [True] * 4, [[True, False, True]], [2, 0, 1], [0.5, 0, 1],
                                   ["a", "b", "c"], True])
def test_normalize_invalid(value):
    with pytest.raises(ValueError, match=INTEGRALITY_MSG):
        normalize_integrality(value, B3)


def test_no_integer_in_bounds():
    bounds = np.array([[-1.0, 1.0], [0.2, 0.8]])
    with pytest.raises(ValueError, match=re.escape("integer variable 1 has no integer value within its bounds")):
        normalize_integrality([False, True], bounds)
    normalize_integrality([True, True], np.array([[-1.0, 1.0], [0.2, 1.0]]))


# ---------------------------------------------------------------- Objective.transform


def test_transform_identity_without_integrality():
    X = np.random.default_rng(0).uniform(-5, 5, (4, 3))
    assert Objective(sphere).transform(X) is X
    assert Objective(sphere, integrality=None, bounds=B3).transform(X) is X


def test_transform_rounds_half_to_even_and_clips():
    bounds = np.array([[-0.5, 2.5], [-5.0, 5.0]])
    integrality = normalize_integrality([True, False], bounds)
    obj = Objective(sphere, integrality=integrality, bounds=bounds)
    X = np.array([[-0.5, 0.3], [0.5, 1.7], [1.5, -2.2], [2.5, 4.9], [1.49, 0.0]])
    X_orig = X.copy()
    out = obj.transform(X)
    np.testing.assert_array_equal(out[:, 0], [0.0, 0.0, 2.0, 2.0, 1.0])
    np.testing.assert_array_equal(out[:, 1], X_orig[:, 1])
    np.testing.assert_array_equal(X, X_orig)


def test_transform_clips_to_inner_integer_range():
    bounds = np.array([[0.6, 3.4]])
    obj = Objective(sphere, integrality=normalize_integrality([True], bounds), bounds=bounds)
    np.testing.assert_array_equal(obj.transform(np.array([[0.6], [3.4]]))[:, 0], [1.0, 3.0])


# ---------------------------------------------------------------- optimizers


@pytest.mark.parametrize("method", METHOD_NAMES)
@pytest.mark.parametrize("vectorized", [False, True])
def test_function_sees_only_integers(method, vectorized):
    seen = []
    bounds = [(-5, 5), (0.5, 3.7), (-5, 5)]

    def f(x):
        seen.append(np.array(x, copy=True))
        return shifted(x)

    def f_vec(X):
        seen.extend(np.array(X, copy=True))
        return np.array([shifted(r) for r in X])

    res = make(method).minimize(f_vec if vectorized else f, bounds, integrality=[True, True, False],
                                vectorized=vectorized)
    seen = np.array(seen)
    assert len(seen) == res.nfev
    np.testing.assert_array_equal(seen[:, :2], np.round(seen[:, :2]))
    assert np.all((seen[:, 1] >= 1) & (seen[:, 1] <= 3))
    assert not np.all(seen[:, 2] == np.round(seen[:, 2]))
    assert res.x[0] == np.round(res.x[0]) and 1 <= res.x[1] <= 3 and res.x[1] == np.round(res.x[1])
    assert isinstance(res.x[0], np.floating)
    assert res.fun == shifted(res.x)


@pytest.mark.parametrize("method", METHOD_NAMES)
def test_all_false_equals_no_integrality(method):
    plain = make(method).minimize(shifted, B3)
    flagged = make(method).minimize(shifted, B3, integrality=[False] * 3)
    np.testing.assert_array_equal(plain.x, flagged.x)
    np.testing.assert_array_equal(plain.history, flagged.history)
    assert plain.nfev == flagged.nfev


@pytest.mark.parametrize("method", METHOD_NAMES)
def test_integrality_errors(method):
    with pytest.raises(ValueError, match=INTEGRALITY_MSG):
        make(method).minimize(shifted, B3, integrality=[True, False])
    with pytest.raises(ValueError, match="has no integer value"):
        make(method).minimize(shifted, [(0.1, 0.9), (-1, 1), (-1, 1)], integrality=[True, False, False])


@pytest.mark.parametrize("method", METHOD_NAMES)
def test_integrality_with_constraints(method):
    seen = []

    def g(x):
        seen.append(x[0])
        return x[0] - 2.0  # x0 <= 2

    res = make(method).minimize(shifted, B3, integrality=[True, False, False], constraints=g)
    assert np.all(np.array(seen) == np.round(seen))
    assert res.feasible
    assert res.x[0] <= 2 and res.x[0] == np.round(res.x[0])


# ---------------------------------------------------------------- convergence (DESIGN §18)


@pytest.mark.parametrize("method, options, check", [
    ("de", {"population_size": 30, "generations": 100}, lambda f: abs(f - 0.32) < 1e-3),
    ("eda", {"population_size": 50, "generations": 100}, lambda f: abs(f - 0.32) < 1e-3),
    ("ga", {"population_size": 40, "generations": 100}, lambda f: f < 0.33),
    ("qga", {"population_size": 20, "generations": 200}, lambda f: f < 0.5),
])
def test_mixed_integer_convergence(method, options, check):
    res = METHODS[method](seed=0, **options).minimize(shifted, B3, integrality=[1, 1, 0])
    np.testing.assert_array_equal(res.x[:2], [3.0, -1.0])
    assert check(res.fun)
