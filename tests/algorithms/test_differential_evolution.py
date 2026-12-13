import numpy as np
import pytest

from benchmarks import HEAT_EXCHANGER_BOUNDS, heat_exchanger, sphere
from relaxgen import DifferentialEvolution, curve_fit_objective
from relaxgen.algorithms.differential_evolution import DifferentialEvolution as DEFromModule


def test_exported_from_algorithms_package():
    assert DifferentialEvolution is DEFromModule


def test_defaults():
    de = DifferentialEvolution()
    assert de.population_size == 50
    assert de.generations == 200


TYPE_ERRORS = [
    {"population_size": 4.0},
    {"generations": True},
    {"mutation": "0.5"},
    {"crossover": None},
]

VALUE_ERRORS = [
    {"population_size": 3},
    {"generations": 0},
    {"mutation": 0.0},
    {"mutation": 2.01},
    {"crossover": -0.01},
    {"crossover": 1.01},
    {"mutation": np.nan},
]


@pytest.mark.parametrize("kwargs", TYPE_ERRORS, ids=str)
def test_type_errors(kwargs):
    with pytest.raises(TypeError):
        DifferentialEvolution(**kwargs)


@pytest.mark.parametrize("kwargs", VALUE_ERRORS, ids=str)
def test_value_errors(kwargs):
    with pytest.raises(ValueError):
        DifferentialEvolution(**kwargs)


def test_valid_boundary_values():
    DifferentialEvolution(population_size=4, mutation=2.0, crossover=0.0)
    DifferentialEvolution(mutation=1e-3, crossover=1.0)


def _record_calls(func):
    calls = []

    def wrapped(X):
        calls.append(X.copy())
        return func(X)

    return wrapped, calls


def test_one_vectorized_call_per_generation():
    f, calls = _record_calls(lambda X: np.sum(X**2, axis=1))
    DifferentialEvolution(population_size=6, generations=4, seed=0).minimize(f, [(-1, 1)] * 3, vectorized=True)
    assert len(calls) == 5
    assert all(c.shape == (6, 3) for c in calls)


def test_zero_crossover_changes_one_coordinate():
    f, calls = _record_calls(lambda X: np.sum(X**2, axis=1))
    DifferentialEvolution(population_size=8, generations=1, crossover=0.0, seed=0).minimize(
        f, [(-1, 1)] * 4, vectorized=True
    )
    initial, trials = calls
    changed = np.sum(trials != initial, axis=1)
    assert np.all(changed <= 1)
    assert np.sum(changed == 1) >= 6


def test_trials_are_clipped_to_bounds():
    f, calls = _record_calls(lambda X: np.sum(X**2, axis=1))
    DifferentialEvolution(population_size=6, generations=5, mutation=2.0, seed=0).minimize(
        f, [(0, 1), (5, 6)], vectorized=True
    )
    X = np.vstack(calls)
    assert np.all(X[:, 0] >= 0) and np.all(X[:, 0] <= 1)
    assert np.all(X[:, 1] >= 5) and np.all(X[:, 1] <= 6)


# ---------------------------------------------------------------- convergence (DESIGN §8)


def test_sphere_3d():
    res = DifferentialEvolution(population_size=40, generations=150, seed=42).minimize(sphere, [(-5.12, 5.12)] * 3)
    assert res.fun < 1e-2


def test_heat_exchanger_maximize():
    res = DifferentialEvolution(population_size=40, generations=100, seed=42).maximize(
        heat_exchanger, HEAT_EXCHANGER_BOUNDS
    )
    assert res.x.shape == (5,)
    assert res.fun >= 0.65
    assert res.fun == heat_exchanger(res.x)


def test_polynomial_fit(poly_data):
    x, y = poly_data
    res = DifferentialEvolution(population_size=60, generations=300, seed=42).minimize(
        curve_fit_objective("polynomial", x, y), [(-20, 20)] * 6
    )
    assert res.fun < 1e-2
