import numpy as np
import pytest

from relaxgen.core import best_index, better_or_equal, deb_fitness


def test_deb_fitness_without_constraints_returns_same_object():
    F = np.array([3.0, 1.0, 2.0])
    assert deb_fitness(F, None) is F


def test_deb_fitness_mixed():
    F = np.array([3.0, 1.0, 5.0, 2.0])
    V = np.array([0.0, 0.0, 2.0, 0.5])
    # f_max = 3 (largest feasible F); infeasible -> f_max + V
    np.testing.assert_array_equal(deb_fitness(F, V), [3.0, 1.0, 5.0, 3.5])


def test_deb_fitness_no_feasible_uses_violation():
    F = np.array([-10.0, 4.0, 7.0])
    V = np.array([0.3, 0.1, 2.0])
    np.testing.assert_array_equal(deb_fitness(F, V), V)


def test_deb_fitness_ignores_infinite_feasible_values():
    F = np.array([np.inf, 2.0, -1.0])
    V = np.array([0.0, 0.0, 1.0])
    S = deb_fitness(F, V)
    assert S[0] == np.inf and S[1] == 2.0 and S[2] == 3.0


def test_deb_fitness_order_property():
    rng = np.random.default_rng(0)
    for _ in range(20):
        F = rng.normal(size=30) * 10
        V = np.where(rng.random(30) < 0.5, 0.0, rng.uniform(0.1, 5.0, size=30))
        order = np.argsort(deb_fitness(F, V), kind="stable")
        feasible = V[order] == 0
        n_feasible = int(feasible.sum())
        assert np.all(feasible[:n_feasible]) and not np.any(feasible[n_feasible:])
        np.testing.assert_array_equal(np.diff(F[order][:n_feasible]) >= 0, True)
        np.testing.assert_array_equal(np.diff(V[order][n_feasible:]) >= 0, True)


def test_best_index_without_constraints():
    F = np.array([2.0, 0.5, 0.5, 3.0])
    assert best_index(F, None) == 1
    assert isinstance(best_index(F, None), int)


@pytest.mark.parametrize(
    "F, V, expected",
    [
        ([1.0, 0.0, 2.0], [0.5, 0.5, 0.0], 2),  # feasible beats better infeasible
        ([1.0, 0.0, 2.0], [0.5, 0.5, 0.7], 1),  # same violation: lower F
        ([5.0, 0.0], [0.1, 0.2], 0),  # lower violation wins
        ([1.0, 1.0], [0.0, 0.0], 0),  # tie -> first index
        ([np.inf, 3.0], [0.0, 0.0], 1),
    ],
)
def test_best_index_with_constraints(F, V, expected):
    assert best_index(np.array(F), np.array(V)) == expected


def test_better_or_equal_without_constraints():
    F1, F2 = np.array([1.0, 2.0, 3.0]), np.array([2.0, 2.0, 1.0])
    np.testing.assert_array_equal(better_or_equal(F1, None, F2, None), [True, True, False])


def test_better_or_equal_with_constraints():
    F1 = np.array([5.0, 1.0, 1.0, 1.0, 2.0])
    V1 = np.array([0.0, 0.1, 0.2, 0.0, 0.0])
    F2 = np.array([1.0, 9.0, 9.0, 1.0, 1.0])
    V2 = np.array([0.1, 0.1, 0.1, 0.0, 0.0])
    np.testing.assert_array_equal(better_or_equal(F1, V1, F2, V2), [True, True, False, True, False])
