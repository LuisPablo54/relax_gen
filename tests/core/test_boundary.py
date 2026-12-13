import numpy as np
import pytest

from benchmarks import sphere
from relaxgen import EDA, DifferentialEvolution
from relaxgen.core import apply_boundary

BOUNDS = np.array([[0.0, 1.0], [-5.12, 5.12], [10.0, 20.0]])
LOW, HIGH = BOUNDS.T


def _points():
    rng = np.random.default_rng(3)
    return rng.uniform(-60, 60, size=(200, 3))


def _state(rng):
    return rng.bit_generator.state


def test_clip_matches_numpy_and_does_not_consume_rng():
    X = _points()
    rng = np.random.default_rng(0)
    before = _state(rng)
    np.testing.assert_array_equal(apply_boundary(X, BOUNDS, "clip", rng), np.clip(X, LOW, HIGH))
    assert _state(rng) == before


def test_reflect_values():
    bounds = np.array([[0.0, 1.0]])
    X = np.array([[1.2], [-0.3], [2.5], [3.7], [0.4], [-1.0], [1.0], [0.0]])
    rng = np.random.default_rng(0)
    before = _state(rng)
    out = apply_boundary(X, bounds, "reflect", rng)
    np.testing.assert_allclose(out[:, 0], [0.8, 0.3, 0.5, 0.3, 0.4, 1.0, 1.0, 0.0], atol=1e-12)
    assert _state(rng) == before


def test_reflect_stays_within_bounds():
    X = _points()
    out = apply_boundary(X, BOUNDS, "reflect", np.random.default_rng(0))
    assert np.all(out >= LOW) and np.all(out <= HIGH)
    inside = (X >= LOW) & (X <= HIGH)
    np.testing.assert_allclose(out[inside], X[inside], rtol=0, atol=1e-12)


def test_random_replaces_only_outside_values():
    X = _points()
    out = apply_boundary(X, BOUNDS, "random", np.random.default_rng(5))
    assert np.all(out >= LOW) and np.all(out <= HIGH)
    inside = (X >= LOW) & (X <= HIGH)
    np.testing.assert_array_equal(out[inside], X[inside])
    R = np.random.default_rng(5).uniform(LOW, HIGH, size=X.shape)
    np.testing.assert_array_equal(out, np.where(inside, X, R))


def test_random_consumes_full_matrix_even_when_inside():
    X = np.array([[0.5, 0.0, 15.0]])
    rng = np.random.default_rng(1)
    out = apply_boundary(X, BOUNDS, "random", rng)
    np.testing.assert_array_equal(out, X)
    ref = np.random.default_rng(1)
    ref.uniform(LOW, HIGH, size=X.shape)
    assert _state(rng) == _state(ref)


@pytest.mark.parametrize("cls", [DifferentialEvolution, EDA])
def test_boundary_validation(cls):
    with pytest.raises(ValueError):
        cls(boundary="wrap")
    with pytest.raises(TypeError):
        cls(boundary=1)


@pytest.mark.parametrize("cls", [DifferentialEvolution, EDA])
@pytest.mark.parametrize("boundary", ["clip", "reflect", "random"])
def test_optimizers_keep_samples_in_bounds(cls, boundary):
    calls = []

    def f(X):
        calls.append(X.copy())
        return np.sum(X**2, axis=1)

    n, g = 8, 6
    res = cls(population_size=n, generations=g, boundary=boundary, seed=0).minimize(
        f, BOUNDS, vectorized=True
    )
    X = np.vstack(calls)
    assert np.all(X >= LOW) and np.all(X <= HIGH)
    expected = n * (g + 1) if cls is DifferentialEvolution else n + g * (n - 1)
    assert res.nfev == expected == len(X)
    assert res.fun == sphere(res.x)
