import numpy as np
import pytest

from benchmarks import sphere
from relaxgen import EDA, curve_fit_objective


def shifted_sphere(x):
    return float(np.sum((np.asarray(x) - 4.9) ** 2))


def test_model_validation():
    with pytest.raises(ValueError, match="univariate"):
        EDA(model="gaussian")
    with pytest.raises(TypeError):
        EDA(model=2)


@pytest.mark.parametrize("model", ["univariate", "multivariate"])
def test_covariance_scale_always_validated(model):
    for bad in (0.99, 3.01, np.nan):
        with pytest.raises(ValueError):
            EDA(model=model, covariance_scale=bad)
    with pytest.raises(TypeError):
        EDA(model=model, covariance_scale="1.5")
    EDA(model=model, covariance_scale=1)
    EDA(model=model, covariance_scale=3.0)


def test_univariate_ignores_covariance_scale():
    a = EDA(population_size=10, generations=5, seed=0).minimize(sphere, [(-1, 1)] * 2)
    b = EDA(population_size=10, generations=5, covariance_scale=2.5, seed=0).minimize(sphere, [(-1, 1)] * 2)
    np.testing.assert_array_equal(a.history, b.history)


@pytest.mark.parametrize("boundary", ["clip", "reflect", "random"])
def test_multivariate_basic_properties(boundary):
    calls = []

    def f(X):
        calls.append(X.copy())
        return np.sum(X**2, axis=1)

    bounds = [(-1.0, 2.0), (3.0, 4.0), (-10.0, -9.0)]
    res = EDA(population_size=12, generations=8, model="multivariate", boundary=boundary, seed=0).minimize(
        f, bounds, vectorized=True
    )
    X = np.vstack(calls)
    b = np.array(bounds)
    assert np.all(X >= b[:, 0]) and np.all(X <= b[:, 1])
    assert res.nfev == 12 + 8 * 11 == len(X)
    assert res.fun == sphere(res.x)
    assert np.all(np.diff(res.history) <= 0)


def test_multivariate_single_variable():
    res = EDA(population_size=20, generations=30, model="multivariate", seed=0).minimize(
        lambda x: float((x[0] - 0.3) ** 2), [(-1, 1)]
    )
    assert res.x.shape == (1,)
    assert abs(res.x[0] - 0.3) < 1e-3


def test_multivariate_reproducible_and_differs_from_univariate():
    kw = dict(population_size=20, generations=10, seed=3)
    a = EDA(model="multivariate", **kw).minimize(sphere, [(-5, 5)] * 3)
    b = EDA(model="multivariate", **kw).minimize(sphere, [(-5, 5)] * 3)
    c = EDA(model="univariate", **kw).minimize(sphere, [(-5, 5)] * 3)
    np.testing.assert_array_equal(a.history, b.history)
    assert a.history[0] == c.history[0]
    assert not np.array_equal(a.history, c.history)


def test_multivariate_with_degenerate_population():
    res = EDA(population_size=10, generations=10, model="multivariate", seed=0).minimize(lambda x: 1.0, [(-1, 1)] * 3)
    assert res.fun == 1.0
    assert len(res.history) == 11


def test_multivariate_restart_with_few_finite():
    res = EDA(population_size=8, generations=5, model="multivariate", seed=0).minimize(
        lambda x: 1.0 if x[0] < -0.9 else np.nan, [(-1, 1)] * 2
    )
    assert res.nfev == 8 + 5 * 7


# ---------------------------------------------------------------- convergence (DESIGN §18)


def test_polynomial_fit(poly_data):
    x, y = poly_data
    objective = curve_fit_objective("polynomial", x, y)
    res = EDA(population_size=200, generations=300, model="multivariate", seed=0).minimize(
        objective, [(-20, 20)] * 6
    )
    assert res.fun < 1e-4
    assert res.fun == objective(res.x)


def test_shifted_sphere_5d():
    res = EDA(population_size=100, generations=100, model="multivariate", seed=0).minimize(
        shifted_sphere, [(-5, 5)] * 5
    )
    assert res.fun < 0.05
