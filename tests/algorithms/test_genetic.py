import numpy as np
import pytest

from benchmarks import ackley, bump_1d, sphere
from relaxgen import GeneticAlgorithm
from relaxgen.algorithms import decode_binary
from relaxgen.algorithms.genetic import GeneticAlgorithm as GAFromModule


def test_exported_from_algorithms_package():
    assert GeneticAlgorithm is GAFromModule


def test_defaults():
    ga = GeneticAlgorithm()
    assert ga.population_size == 50
    assert ga.generations == 100
    assert ga.seed is None


# ---------------------------------------------------------------- decode_binary


def test_decode_all_zeros_and_all_ones():
    bounds = np.array([[-2.0, 2.0], [10.0, 20.0]])
    bits = np.array([[0] * 8 + [1] * 8, [1] * 8 + [0] * 8], dtype=np.uint8)
    X = decode_binary(bits, bounds, 8)
    assert X.shape == (2, 2)
    assert X[0, 0] == -2.0 and X[0, 1] == 20.0
    assert X[1, 0] == 2.0 and X[1, 1] == 10.0


def test_decode_msb_first():
    bounds = np.array([[0.0, 7.0]])
    bits = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 1]], dtype=np.uint8)
    np.testing.assert_allclose(decode_binary(bits, bounds, 3), [[4.0], [1.0], [3.0]], rtol=0, atol=1e-12)


def test_decode_single_bit():
    np.testing.assert_array_equal(
        decode_binary(np.array([[0], [1]], dtype=np.uint8), np.array([[-1.0, 1.0]]), 1), [[-1.0], [1.0]]
    )


def test_decode_52_bits_endpoints():
    bounds = np.array([[-1.0, 3.0]])
    X = decode_binary(np.array([[0] * 52, [1] * 52], dtype=np.uint8), bounds, 52)
    assert X[0, 0] == -1.0 and X[1, 0] == 3.0


# ---------------------------------------------------------------- validation

TYPE_ERRORS = [
    {"population_size": 10.0},
    {"generations": "5"},
    {"bits_per_variable": 8.0},
    {"selection": 1},
    {"tournament_size": 2.0},
    {"crossover_rate": "0.5"},
    {"mutation_rate": "0.1"},
    {"mutation_rate": True},
    {"elitism": 1.0},
    {"elitism": True},
]

VALUE_ERRORS = [
    {"population_size": 1},
    {"generations": 0},
    {"bits_per_variable": 0},
    {"bits_per_variable": 53},
    {"selection": "bogus"},
    {"tournament_size": 1},
    {"population_size": 10, "tournament_size": 11},
    {"crossover_rate": 1.5},
    {"crossover_rate": -0.1},
    {"mutation_rate": 1.01},
    {"mutation_rate": -0.01},
    {"elitism": -1},
    {"population_size": 10, "elitism": 10},
]


@pytest.mark.parametrize("kwargs", TYPE_ERRORS, ids=str)
def test_type_errors(kwargs):
    with pytest.raises(TypeError):
        GeneticAlgorithm(**kwargs)


@pytest.mark.parametrize("kwargs", VALUE_ERRORS, ids=str)
def test_value_errors(kwargs):
    with pytest.raises(ValueError):
        GeneticAlgorithm(**kwargs)


def test_valid_boundary_values():
    GeneticAlgorithm(population_size=2, tournament_size=2, elitism=1)
    GeneticAlgorithm(bits_per_variable=1, crossover_rate=0.0, mutation_rate=0.0, elitism=0)
    GeneticAlgorithm(bits_per_variable=52, crossover_rate=1.0, mutation_rate=1.0)
    GeneticAlgorithm(population_size=10, tournament_size=10, elitism=9, mutation_rate=None)


def test_tournament_size_only_checked_for_tournament():
    GeneticAlgorithm(population_size=5, selection="ranking", tournament_size=100)
    GeneticAlgorithm(population_size=5, selection="roulette", tournament_size=100)


# ---------------------------------------------------------------- behaviour


@pytest.mark.parametrize("selection", ["tournament", "ranking", "roulette"])
@pytest.mark.parametrize("elitism", [0, 1, 3])
def test_selection_and_elitism(selection, elitism):
    ga = GeneticAlgorithm(population_size=9, generations=6, bits_per_variable=10, selection=selection,
                          elitism=elitism, seed=2)
    res = ga.minimize(sphere, [(-1, 1)] * 2)
    assert res.nfev == 9 + 6 * (9 - elitism)
    assert len(res.history) == 7
    assert np.all(np.diff(res.history) <= 0)
    assert res.fun == sphere(res.x)


def test_odd_offspring_count():
    res = GeneticAlgorithm(population_size=6, generations=5, elitism=1, seed=0).minimize(sphere, [(-1, 1)])
    assert res.nfev == 6 + 5 * 5


def test_single_bit_chromosome():
    res = GeneticAlgorithm(population_size=4, generations=3, bits_per_variable=1, seed=0).minimize(
        lambda x: float(x[0]), [(-1, 1)]
    )
    assert res.x[0] in (-1.0, 1.0)


def test_x_is_on_decoding_grid():
    res = GeneticAlgorithm(population_size=6, generations=3, bits_per_variable=3, seed=0).minimize(sphere, [(0, 7)] * 2)
    np.testing.assert_allclose(res.x, np.round(res.x), rtol=0, atol=1e-12)


def test_no_mutation_no_crossover_runs():
    res = GeneticAlgorithm(population_size=8, generations=5, crossover_rate=0.0, mutation_rate=0.0, seed=1).minimize(
        sphere, [(-1, 1)] * 2
    )
    assert res.fun == sphere(res.x)


# ---------------------------------------------------------------- convergence (DESIGN §8)


def test_sphere_3d():
    res = GeneticAlgorithm(population_size=60, generations=150, bits_per_variable=16, seed=42).minimize(
        sphere, [(-5.12, 5.12)] * 3
    )
    assert res.fun < 1e-2


def test_ackley_2d_minimize():
    res = GeneticAlgorithm(population_size=60, generations=150, seed=42).minimize(ackley, [(-2, 2)] * 2)
    assert np.all(np.abs(res.x) < 0.1)
    assert res.fun < 0.5


def test_bump_1d_maximize():
    res = GeneticAlgorithm(population_size=50, generations=100, seed=42).maximize(bump_1d, [(-2, 2)])
    assert res.x[0] == pytest.approx(0.395, abs=0.05)
    assert res.fun > 1.9
