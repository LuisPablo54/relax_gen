import numpy as np
import pytest

from benchmarks import ackley, bump_1d, sphere
from relaxgen import QuantumGeneticAlgorithm
from relaxgen.algorithms import observe
from relaxgen.algorithms.quantum import QuantumGeneticAlgorithm as QGAFromModule


def test_exported_from_algorithms_package():
    assert QuantumGeneticAlgorithm is QGAFromModule


def test_defaults():
    qga = QuantumGeneticAlgorithm()
    assert qga.population_size == 20
    assert qga.generations == 100


# ---------------------------------------------------------------- observe


def test_observe_superposition_is_fair():
    bits = observe(np.full((200, 200), np.pi / 4), np.random.default_rng(0))
    assert bits.shape == (200, 200)
    assert bits.dtype == np.uint8
    assert set(np.unique(bits)) <= {0, 1}
    assert 0.48 <= bits.mean() <= 0.52


def test_observe_probability_is_sin_squared():
    theta = np.full((300, 300), np.pi / 6)  # P(1) = sin^2(pi/6) = 0.25
    assert observe(theta, np.random.default_rng(1)).mean() == pytest.approx(0.25, abs=0.01)
    assert observe(np.full((100, 100), np.pi / 2 - 0.05), np.random.default_rng(2)).mean() > 0.99
    assert observe(np.zeros((10, 10)), np.random.default_rng(3)).sum() == 0


def test_observe_is_deterministic_given_rng():
    theta = np.full((5, 7), np.pi / 4)
    np.testing.assert_array_equal(observe(theta, np.random.default_rng(9)), observe(theta, np.random.default_rng(9)))


# ---------------------------------------------------------------- validation

TYPE_ERRORS = [
    {"population_size": 5.0},
    {"generations": None},
    {"bits_per_variable": "8"},
    {"rotation_angle": "fast"},
    {"rotation_angle": True},
    {"mutation_rate": None},
]

VALUE_ERRORS = [
    {"population_size": 0},
    {"generations": 0},
    {"bits_per_variable": 0},
    {"bits_per_variable": 53},
    {"rotation_angle": 0.0},
    {"rotation_angle": -0.1},
    {"rotation_angle": np.pi / 4 + 1e-6},
    {"mutation_rate": 1.1},
    {"mutation_rate": -0.1},
]


@pytest.mark.parametrize("kwargs", TYPE_ERRORS, ids=str)
def test_type_errors(kwargs):
    with pytest.raises(TypeError):
        QuantumGeneticAlgorithm(**kwargs)


@pytest.mark.parametrize("kwargs", VALUE_ERRORS, ids=str)
def test_value_errors(kwargs):
    with pytest.raises(ValueError):
        QuantumGeneticAlgorithm(**kwargs)


def test_valid_boundary_values():
    QuantumGeneticAlgorithm(population_size=1, rotation_angle=np.pi / 4, mutation_rate=0.0, bits_per_variable=1)
    QuantumGeneticAlgorithm(rotation_angle=1e-4, mutation_rate=1.0, bits_per_variable=52)


# ---------------------------------------------------------------- behaviour


def test_nfev_formula():
    res = QuantumGeneticAlgorithm(population_size=7, generations=6, bits_per_variable=8, seed=0).minimize(
        sphere, [(-1, 1)] * 2
    )
    assert res.nfev == 7 * 7


def test_multivariable_per_variable_bounds():
    bounds = [(0, 1), (10, 20), (-5, -4)]
    res = QuantumGeneticAlgorithm(population_size=6, generations=10, bits_per_variable=8, seed=0).minimize(
        sphere, bounds
    )
    b = np.array(bounds, dtype=float)
    assert res.x.shape == (3,)
    assert np.all(res.x >= b[:, 0]) and np.all(res.x <= b[:, 1])


def test_full_mutation_still_runs():
    res = QuantumGeneticAlgorithm(population_size=4, generations=5, mutation_rate=1.0, seed=0).minimize(
        sphere, [(-1, 1)]
    )
    assert res.fun == sphere(res.x)


# ---------------------------------------------------------------- convergence (DESIGN §8)


def test_sphere_3d():
    res = QuantumGeneticAlgorithm(population_size=20, generations=200, seed=42).minimize(sphere, [(-5.12, 5.12)] * 3)
    assert res.fun < 1e-2


def test_ackley_2d_minimize():
    res = QuantumGeneticAlgorithm(population_size=20, generations=200, seed=42).minimize(ackley, [(-2, 2)] * 2)
    assert np.all(np.abs(res.x) < 0.1)
    assert res.fun < 0.5


def test_bump_1d_maximize():
    res = QuantumGeneticAlgorithm(population_size=20, generations=100, seed=42).maximize(bump_1d, [(-2, 2)])
    assert res.x[0] == pytest.approx(0.395, abs=0.05)
    assert res.fun > 1.9


def test_bump_1d_minimize():
    res = QuantumGeneticAlgorithm(population_size=20, generations=100, seed=42).minimize(bump_1d, [(-2, 2)])
    assert res.x[0] == pytest.approx(-0.395, abs=0.05)
    assert res.fun < -1.9
