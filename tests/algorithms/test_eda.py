import numpy as np
import pytest

from benchmarks import sphere
from relaxgen import EDA, curve_fit_objective
from relaxgen.algorithms.eda import EDA as EDAFromModule


def test_exported_from_algorithms_package():
    assert EDA is EDAFromModule


def test_defaults():
    eda = EDA()
    assert eda.population_size == 100
    assert eda.generations == 100


TYPE_ERRORS = [
    {"population_size": 10.5},
    {"generations": "10"},
    {"selection_ratio": "half"},
    {"min_sigma": None},
]

VALUE_ERRORS = [
    {"population_size": 3},
    {"generations": 0},
    {"selection_ratio": 0.0},
    {"selection_ratio": 1.01},
    {"min_sigma": 0.0},
    {"min_sigma": 0.51},
]


@pytest.mark.parametrize("kwargs", TYPE_ERRORS, ids=str)
def test_type_errors(kwargs):
    with pytest.raises(TypeError):
        EDA(**kwargs)


@pytest.mark.parametrize("kwargs", VALUE_ERRORS, ids=str)
def test_value_errors(kwargs):
    with pytest.raises(ValueError):
        EDA(**kwargs)


def test_valid_boundary_values():
    EDA(population_size=4, selection_ratio=1.0, min_sigma=0.5)
    EDA(selection_ratio=1e-3, min_sigma=1e-12)


def test_best_is_kept_and_rest_resampled():
    calls = []

    def f(X):
        calls.append(X.copy())
        return np.sum(X**2, axis=1)

    res = EDA(population_size=7, generations=3, seed=0).minimize(f, [(-1, 1)] * 2, vectorized=True)
    assert [c.shape[0] for c in calls] == [7, 6, 6, 6]
    assert res.nfev == 7 + 3 * 6


def test_samples_clipped_to_bounds():
    calls = []

    def f(X):
        calls.append(X.copy())
        return np.sum(X, axis=1)

    EDA(population_size=10, generations=5, min_sigma=0.5, seed=0).minimize(f, [(2, 3)] * 2, vectorized=True)
    X = np.vstack(calls)
    assert np.all((X >= 2) & (X <= 3))


def test_restart_when_few_finite():
    res = EDA(population_size=6, generations=4, seed=0).minimize(
        lambda x: 1.0 if x[0] < -0.9 else np.nan, [(-1, 1)] * 2
    )
    assert len(res.history) == 5
    assert res.nfev == 6 + 4 * 5


# ---------------------------------------------------------------- convergence (DESIGN §8)


def test_sphere_3d():
    res = EDA(population_size=50, generations=100, seed=42).minimize(sphere, [(-5.12, 5.12)] * 3)
    assert res.fun < 1e-4
    assert res.fun == sphere(res.x)


def test_polynomial_fit(poly_data):
    x, y = poly_data
    objective = curve_fit_objective("polynomial", x, y)
    res = EDA(population_size=200, generations=300, seed=42).minimize(objective, [(-20, 20)] * 6)
    assert res.fun < 20
    assert res.fun == objective(res.x)
