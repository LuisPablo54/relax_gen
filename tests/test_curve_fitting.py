import numpy as np
import pytest

import relaxgen
from relaxgen.utils import curve_fit_objective, exponential, polynomial, sine

X = np.linspace(-1, 1, 11)


def test_reexports():
    assert relaxgen.curve_fit_objective is curve_fit_objective


def test_polynomial_model():
    np.testing.assert_allclose(polynomial(X, np.array([1.0, 2.0, 3.0])), 1 + 2 * X + 3 * X**2)
    np.testing.assert_allclose(polynomial(X, np.array([4.0])), np.full_like(X, 4.0))


def test_exponential_model():
    np.testing.assert_allclose(exponential(X, np.array([2.0, -0.5])), 2 * np.exp(-0.5 * X))


def test_sine_model():
    np.testing.assert_allclose(sine(X, np.array([2.0, 3.0, 0.5])), 2 * np.sin(3 * X + 0.5))


@pytest.mark.parametrize(
    "model, params",
    [("polynomial", [1.0, -2.0, 0.5]), ("exponential", [1.5, 0.3]), ("sine", [1.0, 2.0, 0.1]), (polynomial, [3.0])],
)
@pytest.mark.parametrize("metric", ["mse", "rmse", "mae"])
def test_exact_parameters_give_zero(model, params, metric):
    params = np.array(params)
    fn = model if callable(model) else {"polynomial": polynomial, "exponential": exponential, "sine": sine}[model]
    y = fn(X, params)
    objective = curve_fit_objective(model, X, y, metric=metric)
    value = objective(params)
    assert isinstance(value, float)
    assert value == pytest.approx(0.0, abs=1e-12)


def test_metric_values():
    x = np.array([0.0, 1.0, 2.0, 3.0])
    y = np.array([1.0, 1.0, 1.0, 1.0])
    params = np.array([1.0, 0.0, 0.0, 0.0])
    residuals = np.array([0.0, 1.0, -2.0, 3.0])
    y_shifted = y - residuals  # prediction - y == residuals
    assert curve_fit_objective("polynomial", x, y_shifted)(params) == pytest.approx(np.mean(residuals**2))
    assert curve_fit_objective("polynomial", x, y_shifted, metric="rmse")(params) == pytest.approx(
        np.sqrt(np.mean(residuals**2))
    )
    assert curve_fit_objective("polynomial", x, y_shifted, metric="mae")(params) == pytest.approx(
        np.mean(np.abs(residuals))
    )


def test_custom_callable_model():
    def model(x, p):
        return p[0] * x**3

    objective = curve_fit_objective(model, X, 2 * X**3)
    assert objective(np.array([2.0])) == pytest.approx(0.0)
    assert objective(np.array([1.0])) > 0


def test_accepts_lists():
    assert curve_fit_objective("polynomial", [0.0, 1.0], [1.0, 1.0])(np.array([1.0])) == 0.0


def test_non_finite_prediction_returns_inf():
    objective = curve_fit_objective("exponential", np.array([1000.0, 2000.0]), np.array([1.0, 2.0]))
    with np.errstate(all="ignore"):
        assert objective(np.array([1.0, 10.0])) == np.inf


def test_unknown_model_string():
    with pytest.raises(ValueError) as info:
        curve_fit_objective("gaussian", X, X)
    for name in ("polynomial", "exponential", "sine"):
        assert name in str(info.value)


@pytest.mark.parametrize("model", [3, None, ["polynomial"]])
def test_model_wrong_type(model):
    with pytest.raises(TypeError):
        curve_fit_objective(model, X, X)


def test_unknown_metric():
    with pytest.raises(ValueError):
        curve_fit_objective("polynomial", X, X, metric="r2")


@pytest.mark.parametrize(
    "x, y",
    [
        (X, X[:-1]),
        (np.array([]), np.array([])),
        (np.array([0.0, np.nan]), np.array([0.0, 1.0])),
        (np.array([0.0, 1.0]), np.array([0.0, np.inf])),
        (np.zeros((3, 2)), np.zeros(3)),
    ],
)
def test_invalid_data(x, y):
    with pytest.raises(ValueError):
        curve_fit_objective("polynomial", x, y)


@pytest.mark.parametrize("model, params", [("exponential", [1.0]), ("exponential", [1.0, 2.0, 3.0]),
                                           ("sine", [1.0, 2.0]), ("sine", [1.0, 2.0, 3.0, 4.0])])
def test_wrong_number_of_parameters(model, params):
    objective = curve_fit_objective(model, X, X)
    with pytest.raises(ValueError):
        objective(np.array(params))


def test_fit_polynomial_with_shortcut(poly_data):
    x, y = poly_data
    res = relaxgen.minimize(curve_fit_objective("polynomial", x, y), [(-20, 20)] * 6, seed=42,
                            population_size=60, generations=300)
    np.testing.assert_allclose(res.x, [1, 1, -14, 3, -4, 1], atol=0.5)


def test_fit_exponential_with_eda():
    x = np.linspace(0, 2, 20)
    y = 1.5 * np.exp(0.8 * x)
    res = relaxgen.minimize(curve_fit_objective("exponential", x, y), [(0, 5), (-2, 2)], method="eda",
                            seed=1, population_size=50, generations=100)
    assert res.fun < 0.1
    assert res.history[-1] < res.history[0]
