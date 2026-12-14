import random

import numpy as np
import pytest

from benchmarks import sphere
from relaxgen import EDA, DifferentialEvolution, GeneticAlgorithm, QuantumGeneticAlgorithm, SymbolicRegressor
from relaxgen.core import make_rng, validate_seed

SEED_MSG = "seed must be None, a non-negative int or a numpy.random.Generator"


@pytest.mark.parametrize("seed", [None, 0, 7, np.int64(3), np.uint8(2)])
def test_validate_seed_accepts(seed):
    assert validate_seed(seed) is seed


def test_validate_seed_accepts_generator():
    gen = np.random.default_rng(0)
    assert validate_seed(gen) is gen


@pytest.mark.parametrize("seed", [True, False, 1.0, "1", [1], np.random.RandomState(0)])
def test_validate_seed_type_error(seed):
    with pytest.raises(TypeError, match=SEED_MSG):
        validate_seed(seed)


@pytest.mark.parametrize("seed", [-1, np.int64(-5)])
def test_validate_seed_negative(seed):
    with pytest.raises(ValueError):
        validate_seed(seed)


def test_make_rng_matches_default_rng():
    rng = make_rng(5)
    assert isinstance(rng, np.random.Generator)
    np.testing.assert_array_equal(rng.random(5), np.random.default_rng(5).random(5))
    gen = np.random.default_rng(1)
    assert make_rng(gen) is gen
    assert isinstance(make_rng(None), np.random.Generator)


ALL_CLASSES = [GeneticAlgorithm, QuantumGeneticAlgorithm, DifferentialEvolution, EDA, SymbolicRegressor]


@pytest.mark.parametrize("cls", ALL_CLASSES)
def test_constructor_stores_validated_seed(cls):
    assert cls(seed=3).seed == 3
    assert cls().seed is None


@pytest.mark.parametrize("cls", ALL_CLASSES)
def test_constructor_rejects_bad_seed(cls):
    with pytest.raises(TypeError):
        cls(seed="abc")
    with pytest.raises(ValueError):
        cls(seed=-1)


def test_generator_seed_advances_between_calls():
    opt = DifferentialEvolution(population_size=6, generations=3, seed=np.random.default_rng(0))
    res1 = opt.minimize(sphere, [(-1, 1)] * 2)
    res2 = opt.minimize(sphere, [(-1, 1)] * 2)
    assert not np.array_equal(res1.history, res2.history)


def test_fresh_generator_equals_int_seed():
    bounds = [(-1, 1)] * 2
    r_int = DifferentialEvolution(population_size=6, generations=3, seed=4).minimize(sphere, bounds)
    r_gen = DifferentialEvolution(population_size=6, generations=3,
                                  seed=np.random.default_rng(4)).minimize(sphere, bounds)
    np.testing.assert_array_equal(r_int.x, r_gen.x)
    np.testing.assert_array_equal(r_int.history, r_gen.history)


OPTIMIZERS = [
    GeneticAlgorithm(population_size=6, generations=3, bits_per_variable=8, seed=0),
    QuantumGeneticAlgorithm(population_size=4, generations=3, bits_per_variable=8, seed=0),
    DifferentialEvolution(population_size=6, generations=3, seed=0),
    EDA(population_size=6, generations=3, seed=0),
]


@pytest.mark.parametrize("opt", OPTIMIZERS, ids=lambda o: type(o).__name__)
def test_global_random_state_untouched(opt):
    np.random.seed(123)
    random.seed(123)
    np_state = np.random.get_state()
    py_state = random.getstate()
    opt.minimize(sphere, [(-1, 1)] * 2)
    assert np.random.get_state()[2] == np_state[2]
    np.testing.assert_array_equal(np.random.get_state()[1], np_state[1])
    assert random.getstate() == py_state


def test_symbolic_regressor_global_random_state_untouched():
    np.random.seed(123)
    random.seed(123)
    np_state = np.random.get_state()
    py_state = random.getstate()
    x = np.linspace(-1, 1, 10)
    SymbolicRegressor(population_size=10, generations=2, seed=0).fit(x, 2 * x)
    assert np.random.get_state()[2] == np_state[2]
    np.testing.assert_array_equal(np.random.get_state()[1], np_state[1])
    assert random.getstate() == py_state
