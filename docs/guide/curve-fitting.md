# Curve fitting

Fitting a model `y = model(x, params)` to data is an optimization problem: find the `params` that minimize the
error between the model and the data. [`curve_fit_objective`][relaxgen.curve_fit_objective] builds that error
function for you; any optimizer then minimizes it.

```python
import numpy as np
from relaxgen import curve_fit_objective, minimize

rng = np.random.default_rng(0)
x = np.linspace(0, 4, 40)
y = 2.5 * np.exp(-0.8 * x) + rng.normal(0, 0.05, x.size)   # noisy data

objective = curve_fit_objective("exponential", x, y)        # model a * exp(b * x)
res = minimize(objective, bounds=[(0, 5), (-3, 0)], seed=0, population_size=40, generations=200)
print(res.x)     # ~[2.5, -0.8]: the fitted (a, b)
print(res.fun)   # mean squared error of the fit
```

## Built-in models

| `model=` | Formula | Parameters |
|---|---|---|
| `"polynomial"` | `p[0] + p[1]*x + p[2]*x**2 + ...` | any number (degree + 1) |
| `"exponential"` | `a * exp(b * x)` | `(a, b)` |
| `"sine"` | `a * sin(b * x + c)` | `(a, b, c)` |

The number of parameters is the number of `bounds` pairs you pass to the optimizer.

```python
x = np.linspace(-2, 2, 21)
y = 1 + x - 14 * x**2 + 3 * x**3
objective = curve_fit_objective("polynomial", x, y)
res = minimize(objective, bounds=[(-20, 20)] * 4, seed=0, population_size=60, generations=300)
print(np.round(res.x, 4))   # [1, 1, -14, 3]
```

## Your own model

Pass any callable `model(x, params)` that returns the predictions for all `x` at once:

```python
def logistic(x, p):
    return p[0] / (1 + np.exp(-p[1] * (x - p[2])))

x = np.linspace(0, 10, 30)
y = logistic(x, [3.0, 1.2, 5.0]) + rng.normal(0, 0.02, x.size)
res = minimize(curve_fit_objective(logistic, x, y), bounds=[(0, 10), (0, 5), (0, 10)], seed=0)
print(res.x)   # ~[3, 1.2, 5]
```

If the model returns `NaN` or `inf` for some parameters, the error is `inf` and those parameters simply lose.

## Error metrics

`metric` selects the error: `"mse"` (mean squared error, default), `"rmse"` (its square root) or `"mae"` (mean
absolute error, less sensitive to outliers).

```python
x = np.linspace(0, 2 * np.pi, 50)
y = 1.5 * np.sin(2 * x + 0.5) + rng.normal(0, 0.05, x.size)
res = minimize(curve_fit_objective("sine", x, y, metric="mae"),
               bounds=[(0, 3), (0, 4), (-np.pi, np.pi)], seed=0, population_size=40, generations=200)
print(res.x)   # ~[1.5, 2, 0.5]
```

## Choosing bounds

Bounds are the search space: they must contain the true parameters, but the tighter they are, the faster and
more reliable the search. Use what you know about the problem (signs, orders of magnitude, a period). Symmetric
models can have several equivalent optima, e.g. `a * sin(b*x + c)` with `(-a, b, c + pi)`: restricting `a > 0`
removes the ambiguity.

## Which algorithm?

Differential evolution (the default) is the recommended choice. The parameters of a polynomial are strongly
correlated, which a univariate EDA handles poorly; the multivariate EDA learns those correlations:

```python
from relaxgen import EDA

x = np.linspace(-2, 2, 21)
y = 1 + x - 14 * x**2 + 3 * x**3 - 4 * x**4 + x**5
objective = curve_fit_objective("polynomial", x, y)

eda = EDA(model="multivariate", population_size=200, generations=300, seed=0)
print(np.round(eda.minimize(objective, bounds=[(-20, 20)] * 6).x, 2))   # ~[1, 1, -14, 3, -4, 1]
```

If the multivariate model converges prematurely, increase `covariance_scale` (e.g. `2.0`) or use DE.
See [Curve fitting](../api/curve-fitting.md) in the API reference.
