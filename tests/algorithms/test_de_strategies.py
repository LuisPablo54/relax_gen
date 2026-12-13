import numpy as np
import pytest

from benchmarks import sphere
from relaxgen import DifferentialEvolution

STRATEGIES = ["rand/1/bin", "best/1/bin", "current-to-best/1/bin", "rand/2/bin"]
BOUNDARIES = ["clip", "reflect", "random"]


def shifted_sphere(x):
    return float(np.sum((np.asarray(x) - 4.9) ** 2))


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_strategy_runs_within_bounds(strategy):
    calls = []

    def f(X):
        calls.append(X.copy())
        return np.sum(X**2, axis=1)

    bounds = [(0.0, 1.0), (-3.0, -2.0)]
    res = DifferentialEvolution(population_size=8, generations=5, strategy=strategy, seed=0).minimize(
        f, bounds, vectorized=True
    )
    X = np.vstack(calls)
    assert np.all(X[:, 0] >= 0) and np.all(X[:, 0] <= 1) and np.all(X[:, 1] >= -3) and np.all(X[:, 1] <= -2)
    assert res.nfev == 8 * 6 == len(X)
    assert len(calls) == 6


def test_strategies_give_different_runs():
    runs = [DifferentialEvolution(population_size=8, generations=5, strategy=s, seed=0).minimize(
        sphere, [(-5, 5)] * 3).history for s in STRATEGIES]
    np.testing.assert_array_equal(runs[0][0], runs[1][0])  # same initial population
    assert len({tuple(h) for h in runs}) == len(STRATEGIES)


def test_rand2_requires_six_individuals():
    with pytest.raises(ValueError, match="rand/2/bin"):
        DifferentialEvolution(population_size=5, strategy="rand/2/bin")
    DifferentialEvolution(population_size=6, strategy="rand/2/bin")
    DifferentialEvolution(population_size=4, strategy="best/1/bin")
    DifferentialEvolution(population_size=4, strategy="current-to-best/1/bin")


def test_strategy_validation():
    with pytest.raises(ValueError, match="rand/1/bin"):
        DifferentialEvolution(strategy="rand/1/exp")
    with pytest.raises(TypeError):
        DifferentialEvolution(strategy=None)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_strategy_with_constraints(strategy):
    res = DifferentialEvolution(population_size=20, generations=60, strategy=strategy, seed=0).minimize(
        sphere, [(-2, 2)] * 2, constraints=lambda x: 1 - x[0] - x[1]
    )
    assert res.feasible
    assert res.fun < 0.6


# ---------------------------------------------------------------- convergence (DESIGN §18)


@pytest.mark.parametrize("boundary", BOUNDARIES)
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_shifted_sphere_5d(strategy, boundary):
    res = DifferentialEvolution(population_size=30, generations=150, strategy=strategy, boundary=boundary,
                                seed=0).minimize(shifted_sphere, [(-5, 5)] * 5)
    # Looser limits for the slowest pairs: best/1+clip (observed <= 5e-2) and rand/2+random (observed 2e-3..2.3e-2).
    limit = {("best/1/bin", "clip"): 0.1, ("rand/2/bin", "random"): 0.05}.get((strategy, boundary), 1e-2)
    assert res.fun < limit
