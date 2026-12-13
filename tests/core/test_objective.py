import re
import warnings

import numpy as np
import pytest

from benchmarks import sphere, sphere_vectorized
from relaxgen import DifferentialEvolution
from relaxgen.core import Objective

SCALAR_MSG = re.escape("objective function must return a real scalar")
VEC_MSG = re.escape("vectorized objective must return an array of shape (n,)")


def test_initial_state():
    obj = Objective(sphere)
    assert obj.nfev == 0
    assert obj.sign == 1.0
    assert Objective(sphere, maximize=True).sign == -1.0


def test_per_individual_receives_1d_copies():
    seen = []

    def f(x):
        seen.append(x.shape)
        value = float(np.sum(x))
        x[:] = 1e6
        return value

    X = np.arange(6, dtype=float).reshape(3, 2)
    X_orig = X.copy()
    F = Objective(f)(X)
    assert seen == [(2,)] * 3
    np.testing.assert_array_equal(X, X_orig)
    np.testing.assert_array_equal(F, [1.0, 5.0, 9.0])
    assert F.dtype == np.float64 and F.shape == (3,)


def test_single_variable_shape():
    shapes = []
    Objective(lambda x: shapes.append(x.shape) or 0.0)(np.zeros((2, 1)))
    assert shapes == [(1,), (1,)]


def test_nfev_counts_individuals():
    obj = Objective(sphere)
    obj(np.zeros((4, 2)))
    obj(np.zeros((3, 2)))
    assert obj.nfev == 7
    vobj = Objective(sphere_vectorized, vectorized=True)
    vobj(np.zeros((5, 2)))
    assert vobj.nfev == 5


def test_maximize_internal_scale_and_to_user():
    obj = Objective(sphere, maximize=True)
    F = obj(np.array([[1.0, 2.0]]))
    np.testing.assert_array_equal(F, [-5.0])
    assert obj.to_user(F[0]) == 5.0
    np.testing.assert_array_equal(obj.to_user(np.array([-1.0, 2.0])), [1.0, -2.0])
    assert Objective(sphere).to_user(3.0) == 3.0


@pytest.mark.parametrize("maximize", [False, True])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_becomes_plus_inf(maximize, bad):
    obj = Objective(lambda x: bad if x[0] > 0 else 1.0, maximize=maximize)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        F = obj(np.array([[1.0], [-1.0]]))
    assert F[0] == np.inf
    assert F[1] == obj.sign * 1.0


@pytest.mark.parametrize("ret", [3, np.float32(3.0), np.array(3.0), np.array([3.0]), [3.0], np.int64(3)])
def test_accepts_real_scalars(ret):
    np.testing.assert_array_equal(Objective(lambda x: ret)(np.zeros((2, 1))), [3.0, 3.0])


@pytest.mark.parametrize("ret", [None, 1 + 2j, np.complex128(1.0), np.array([1.0, 2.0]), np.zeros((2, 2))])
def test_rejects_non_scalars(ret):
    with pytest.raises(TypeError, match=SCALAR_MSG):
        Objective(lambda x: ret)(np.zeros((2, 1)))


def test_vectorized_single_call():
    calls = []

    def f(X):
        calls.append(X.shape)
        return np.sum(X, axis=1)

    X = np.ones((4, 3))
    F = Objective(f, vectorized=True)(X)
    assert calls == [(4, 3)]
    np.testing.assert_array_equal(F, [3.0] * 4)


def test_vectorized_receives_copy():
    def f(X):
        out = np.sum(X, axis=1)
        X[:] = 0.0
        return out

    X = np.ones((2, 2))
    Objective(f, vectorized=True)(X)
    np.testing.assert_array_equal(X, np.ones((2, 2)))


def test_vectorized_accepts_list():
    F = Objective(lambda X: [float(r.sum()) for r in X], vectorized=True)(np.ones((2, 2)))
    np.testing.assert_array_equal(F, [2.0, 2.0])


@pytest.mark.parametrize(
    "func",
    [lambda X: np.sum(X, axis=1, keepdims=True), lambda X: 1.0, lambda X: np.zeros(len(X) + 1), lambda X: X],
)
def test_vectorized_wrong_shape(func):
    with pytest.raises(ValueError, match=VEC_MSG):
        Objective(func, vectorized=True)(np.ones((3, 2)))


@pytest.mark.parametrize("out", [np.array([1 + 2j, 3.0]), np.array([1.0, 2.0], dtype=complex)])
def test_vectorized_complex_output(out):
    with pytest.raises(TypeError, match="vectorized objective must return real values"):
        Objective(lambda X: out, vectorized=True)(np.ones((2, 1)))


def test_vectorized_non_finite_becomes_plus_inf():
    F = Objective(lambda X: np.array([np.nan, -np.inf, 2.0]), vectorized=True, maximize=True)(np.ones((3, 1)))
    np.testing.assert_array_equal(F, [np.inf, np.inf, -2.0])


def test_exceptions_propagate():
    def f(x):
        raise ZeroDivisionError("boom")

    with pytest.raises(ZeroDivisionError, match="boom"):
        Objective(f)(np.zeros((1, 1)))


def test_func_must_be_callable():
    with pytest.raises(TypeError, match="func must be callable"):
        DifferentialEvolution(population_size=5, generations=1).minimize("not callable", [(0, 1)])
