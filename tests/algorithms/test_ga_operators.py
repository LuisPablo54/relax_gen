import re

import numpy as np
import pytest

from benchmarks import sphere
from relaxgen import GeneticAlgorithm

BOUNDS = [(-1.0, 2.0), (0.0, 5.0)]
LOW, HIGH = np.array(BOUNDS).T
SEL_MSG = re.escape("selection callable must return n_parents integer indices in [0, population_size)")
CX_MSG = re.escape("crossover callable must return two arrays of shape (p, L) with values 0/1")
MUT_MSG = re.escape("mutation callable must return an array of shape (n_off, L) with values 0/1")


def ga(**kw):
    params = dict(population_size=8, generations=6, bits_per_variable=8, seed=0)
    params.update(kw)
    return GeneticAlgorithm(**params)


@pytest.mark.parametrize("crossover", ["one_point", "two_point", "uniform"])
@pytest.mark.parametrize("elitism", [0, 1])
def test_builtin_crossovers(crossover, elitism):
    res = ga(crossover=crossover, elitism=elitism).minimize(sphere, BOUNDS)
    assert np.all(res.x >= LOW) and np.all(res.x <= HIGH)
    assert res.nfev == 8 + 6 * (8 - elitism)
    assert res.fun == sphere(res.x)
    assert np.all(np.diff(res.history) <= 0)


@pytest.mark.parametrize("crossover", ["one_point", "two_point", "uniform"])
def test_single_bit_chromosome(crossover):
    res = ga(crossover=crossover, bits_per_variable=1).minimize(lambda x: float(x[0]), [(-1, 1)])
    assert res.x[0] in (-1.0, 1.0)


def test_crossovers_differ():
    xs = [ga(crossover=c, generations=10).minimize(sphere, BOUNDS).history
          for c in ("one_point", "two_point", "uniform")]
    assert not np.array_equal(xs[0], xs[1]) or not np.array_equal(xs[0], xs[2])


def test_operator_type_errors():
    with pytest.raises(TypeError, match="crossover_rate"):
        GeneticAlgorithm(crossover=0.5)
    with pytest.raises(TypeError, match="mutation_rate"):
        GeneticAlgorithm(mutation=0.1)
    with pytest.raises(TypeError):
        GeneticAlgorithm(selection=3)


def test_operator_value_errors():
    with pytest.raises(ValueError, match="one_point"):
        GeneticAlgorithm(crossover="three_point")
    with pytest.raises(ValueError, match="bit_flip"):
        GeneticAlgorithm(mutation="gaussian")
    with pytest.raises(ValueError):
        GeneticAlgorithm(selection="bogus")


def test_tournament_size_ignored_for_callable_selection():
    GeneticAlgorithm(population_size=5, selection=lambda f, n, rng: np.zeros(n, dtype=int), tournament_size=100)


# ---------------------------------------------------------------- selection callable


def test_selection_callable_arguments():
    seen = []

    def select(fitness, n_parents, rng):
        seen.append((fitness.shape, n_parents, isinstance(rng, np.random.Generator)))
        fitness[:] = -1.0  # receives a copy
        return np.arange(n_parents) % len(fitness)

    res = ga(elitism=1, population_size=7, selection=select).minimize(sphere, BOUNDS)
    # n_off = 6 -> 6 parents (already even)
    assert seen == [((7,), 6, True)] * 6
    assert res.fun == sphere(res.x)


def test_selection_callable_receives_deb_fitness():
    fits = []

    def select(fitness, n_parents, rng):
        fits.append(fitness.copy())
        return rng.integers(0, len(fitness), n_parents)

    ga(selection=select, generations=1).minimize(sphere, BOUNDS, constraints=lambda x: x[0])
    fitness = fits[0]
    assert fitness.shape == (8,)


def test_selection_always_first_converges():
    calls = []

    def f(X):
        calls.append(X.copy())
        return np.sum(X**2, axis=1)

    ga(selection=lambda fit, n, rng: np.zeros(n, dtype=np.int64), mutation_rate=0.0, elitism=0).minimize(
        f, BOUNDS, vectorized=True
    )
    for offspring in calls[1:]:
        assert np.all(offspring == offspring[0])


@pytest.mark.parametrize("bad", [
    lambda f, n, rng: np.zeros(n + 1, dtype=int),
    lambda f, n, rng: np.full(n, len(f)),
    lambda f, n, rng: np.full(n, -1),
    lambda f, n, rng: np.zeros(n) + 0.5,
    lambda f, n, rng: None,
])
def test_selection_callable_invalid_return(bad):
    with pytest.raises(ValueError, match=SEL_MSG):
        ga(selection=bad).minimize(sphere, BOUNDS)


# ---------------------------------------------------------------- crossover callable


def test_crossover_callable_called_with_crossing_pairs():
    seen = []

    def cross(a, b, rng):
        seen.append((a.shape, b.shape))
        assert set(np.unique(a)) <= {0, 1}
        return b.copy(), a.copy()

    res = ga(crossover=cross, crossover_rate=1.0, elitism=0).minimize(sphere, BOUNDS)
    assert seen == [((4, 16), (4, 16))] * 6
    assert res.nfev == 8 + 6 * 8


def test_crossover_callable_not_called_when_no_pair_crosses():
    def cross(a, b, rng):
        raise AssertionError("must not be called")

    ga(crossover=cross, crossover_rate=0.0).minimize(sphere, BOUNDS)


def test_crossover_callable_accepts_bool_and_int_arrays():
    ga(crossover=lambda a, b, rng: (a.astype(bool), b.astype(np.int64)), crossover_rate=1.0).minimize(sphere, BOUNDS)


@pytest.mark.parametrize("bad", [
    lambda a, b, rng: a,
    lambda a, b, rng: (a, b, a),
    lambda a, b, rng: (a[:, :-1], b),
    lambda a, b, rng: (a * 2 + 1, b),
])
def test_crossover_callable_invalid_return(bad):
    with pytest.raises(ValueError, match=CX_MSG):
        ga(crossover=bad, crossover_rate=1.0).minimize(sphere, BOUNDS)


# ---------------------------------------------------------------- mutation callable


def test_mutation_callable_receives_children_and_effective_rate():
    seen = []

    def mutate(children, rate, rng):
        seen.append((children.shape, rate))
        return children

    ga(mutation=mutate, elitism=1).minimize(sphere, BOUNDS)
    assert seen == [((7, 16), 1 / 16)] * 6
    seen.clear()
    ga(mutation=mutate, mutation_rate=0.2, elitism=2).minimize(sphere, BOUNDS)
    assert seen == [((6, 16), 0.2)] * 6


def test_identity_mutation_without_crossover_keeps_genotypes():
    calls = []

    def f(X):
        calls.append(X.copy())
        return np.sum(X**2, axis=1)

    ga(mutation=lambda c, r, rng: c, crossover_rate=0.0, elitism=0).minimize(f, BOUNDS, vectorized=True)
    initial = {tuple(r) for r in calls[0]}
    for offspring in calls[1:]:
        assert {tuple(r) for r in offspring} <= initial


@pytest.mark.parametrize("bad", [
    lambda c, r, rng: c[:-1],
    lambda c, r, rng: c + 2,
    lambda c, r, rng: None,
])
def test_mutation_callable_invalid_return(bad):
    with pytest.raises(ValueError, match=MUT_MSG):
        ga(mutation=bad).minimize(sphere, BOUNDS)
