import dataclasses

import numpy as np
import pytest

import relaxgen
from benchmarks import sphere
from relaxgen import SymbolicRegressor
from relaxgen.algorithms import Node
from relaxgen.api import METHODS
from relaxgen.core import GenerationState, RegressionState

SMALL = {
    "de": {"population_size": 6, "generations": 5},
    "eda": {"population_size": 6, "generations": 5},
    "ga": {"population_size": 6, "generations": 5, "bits_per_variable": 10},
    "qga": {"population_size": 5, "generations": 5, "bits_per_variable": 10},
}
BOUNDS = [(-3.0, 3.0)] * 2
METHOD_NAMES = sorted(METHODS)


def make(method, **kw):
    return METHODS[method](seed=0, **{**SMALL[method], **kw})


@pytest.mark.parametrize("method", METHOD_NAMES)
@pytest.mark.parametrize("maximize", [False, True], ids=["min", "max"])
def test_states_cover_every_generation(method, maximize):
    states = []
    opt = make(method)
    func = (lambda x: -sphere(x)) if maximize else sphere
    res = (opt.maximize if maximize else opt.minimize)(func, BOUNDS, callback=states.append)
    assert [s.generation for s in states] == list(range(res.nit + 1))
    for s in states:
        assert isinstance(s, GenerationState)
        assert s.history.shape == (s.generation + 1,)
        np.testing.assert_array_equal(s.history, res.history[: s.generation + 1])
        assert s.fun == res.history[s.generation]
        assert s.x.shape == (2,)
        assert s.constraint_violation == 0.0 and s.feasible is True
        assert s.population.ndim == 2 and s.population.shape[1] == 2
        n = s.population.shape[0]
        assert s.population_fun.shape == (n,) and s.population_violation.shape == (n,)
        np.testing.assert_array_equal(s.population_violation, 0.0)
        expected_fun = np.array([func(row) for row in s.population])
        np.testing.assert_array_equal(s.population_fun, expected_fun)  # user scale, also when maximizing
    assert [s.nfev for s in states] == sorted(s.nfev for s in states)
    assert states[-1].nfev == res.nfev
    np.testing.assert_array_equal(states[-1].x, res.x)
    assert states[-1].fun == res.fun


@pytest.mark.parametrize("method", METHOD_NAMES)
def test_state_is_read_only(method):
    states = []
    make(method, generations=1).minimize(sphere, BOUNDS, callback=states.append)
    s = states[0]
    for name in ("x", "history", "population", "population_fun", "population_violation"):
        arr = getattr(s, name)
        assert arr.flags.writeable is False
        with pytest.raises(ValueError):
            arr[...] = 0
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.fun = 0.0


def test_state_arrays_are_copies():
    states = []
    res = make("de").minimize(sphere, BOUNDS, callback=states.append)
    assert not np.shares_memory(states[-1].x, res.x)


@pytest.mark.parametrize("method", METHOD_NAMES)
@pytest.mark.parametrize("ret", [True, 1, "stop"])
def test_truthy_return_stops(method, ret):
    res = make(method).minimize(sphere, BOUNDS, callback=lambda s: ret if s.generation == 2 else None)
    assert res.status == "callback"
    assert res.message == "Stopped by callback."
    assert res.nit == 2
    assert len(res.history) == 3


@pytest.mark.parametrize("ret", [False, 0, None, ""])
def test_falsy_return_continues(ret):
    res = make("de").minimize(sphere, BOUNDS, callback=lambda s: ret)
    assert res.status == "max_generations" and res.nit == 5


@pytest.mark.parametrize("method", METHOD_NAMES)
def test_stop_iteration_stops(method):
    def cb(state):
        if state.generation == 1:
            raise StopIteration

    res = make(method).minimize(sphere, BOUNDS, callback=cb)
    assert res.status == "callback" and res.nit == 1


def test_other_exceptions_propagate():
    def cb(state):
        raise KeyError("boom")

    with pytest.raises(KeyError, match="boom"):
        make("ga").minimize(sphere, BOUNDS, callback=cb)


def test_callback_stop_at_generation_zero():
    res = make("eda").minimize(sphere, BOUNDS, callback=lambda s: True)
    assert res.nit == 0 and res.nfev == 6 and len(res.history) == 1


@pytest.mark.parametrize("method", METHOD_NAMES)
def test_callback_does_not_change_result(method):
    plain = make(method).minimize(sphere, BOUNDS)
    with_cb = make(method).minimize(sphere, BOUNDS, callback=lambda s: None)
    np.testing.assert_array_equal(plain.x, with_cb.x)
    np.testing.assert_array_equal(plain.history, with_cb.history)


@pytest.mark.parametrize("bad", [1, "stop", [print]])
def test_callback_must_be_callable(bad):
    with pytest.raises(TypeError, match="callback must be callable"):
        make("de").minimize(sphere, BOUNDS, callback=bad)
    with pytest.raises(TypeError, match="callback must be callable"):
        relaxgen.minimize(sphere, BOUNDS, callback=bad)


# ---------------------------------------------------------------- SymbolicRegressor

X_LIN = np.linspace(-10, 10, 30)
Y_LIN = 2 * X_LIN + 3


def test_gp_callback_states():
    states = []
    model = SymbolicRegressor(population_size=20, generations=4, seed=0).fit(X_LIN, Y_LIN, callback=states.append)
    assert [s.generation for s in states] == [0, 1, 2, 3, 4]
    for s in states:
        assert isinstance(s, RegressionState)
        assert isinstance(s.expression, str)
        assert isinstance(s.best_tree, Node)
        assert s.history.shape == (s.generation + 1,)
        assert s.history.flags.writeable is False
        assert s.fitness == s.history[-1]
    assert states[-1].fitness == model.fitness_
    assert states[-1].expression == model.expression_
    assert states[-1].best_tree is not model.best_tree_


def test_gp_callback_stops():
    model = SymbolicRegressor(population_size=20, generations=10, seed=0).fit(
        X_LIN, Y_LIN, callback=lambda s: s.generation == 2
    )
    assert model.stop_reason_ == "callback"
    assert model.n_generations_ == 2
    assert len(model.history_) == 3


def test_gp_callback_stop_iteration_and_errors():
    def stop(state):
        raise StopIteration

    model = SymbolicRegressor(population_size=20, generations=5, seed=0).fit(X_LIN, Y_LIN, callback=stop)
    assert model.stop_reason_ == "callback" and model.n_generations_ == 0
    with pytest.raises(TypeError, match="callback must be callable"):
        SymbolicRegressor(population_size=20, generations=2).fit(X_LIN, Y_LIN, callback=3)

    def boom(state):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        SymbolicRegressor(population_size=20, generations=2).fit(X_LIN, Y_LIN, callback=boom)
