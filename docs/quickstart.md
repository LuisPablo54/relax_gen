# Quickstart

This page walks through the basics. The same examples, with plots, are in the
[quickstart notebook](https://github.com/LuisPablo54/relax_gen/blob/main/quickstart.ipynb):

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LuisPablo54/relax_gen/blob/main/quickstart.ipynb)

## Minimize a function

The objective function receives a 1-D NumPy array `x` with one value per variable and returns a number.
`bounds` gives a `(low, high)` pair for each variable.

```python
import numpy as np
from relaxgen import minimize

def sphere(x):
    return np.sum(x**2)

res = minimize(sphere, bounds=[(-5, 5)] * 3, seed=0)
print(res.x)     # ~[0, 0, 0]
print(res.fun)   # ~0
```

`seed=0` makes the run reproducible: the same seed always gives the same result. Without a seed every run is
different.

## The result

Every optimizer returns an [`OptimizeResult`](api/results.md). Printing it shows all its fields:

```python
print(res)
```

The most useful fields are:

| Field | Meaning |
|---|---|
| `x` | Best solution found, shape `(d,)` |
| `fun` | Objective value at `x` |
| `nfev` | Number of evaluated individuals (calls to your function) |
| `nit` | Number of completed generations |
| `history` | Best value found after each generation, shape `(nit + 1,)` |
| `success`, `message`, `status` | Whether a valid solution was found and why the run stopped |

```python
print(res.nfev, res.nit, len(res.history))   # 10050 200 201
print(res.history[0] >= res.history[-1])     # True: the best value never gets worse
```

## Maximize

Use `maximize` with the same arguments. `res.fun` is the real (maximized) value of your function.

```python
from relaxgen import maximize

res = maximize(lambda x: -(x[0] - 1)**2 - (x[1] + 2)**2, bounds=[(-5, 5)] * 2, seed=0)
print(res.x)   # ~[1, -2]
```

## Choose an algorithm

`method` selects the algorithm: `"de"` (differential evolution, the default), `"eda"`, `"ga"` or `"qga"`.
Hyperparameters such as `population_size` and `generations` are passed as keyword arguments.

```python
def ackley(x):
    return (-20 * np.exp(-0.2 * np.sqrt(np.mean(x**2)))
            - np.exp(np.mean(np.cos(2 * np.pi * x))) + 20 + np.e)

results = {}
for method in ("de", "eda", "ga", "qga"):
    results[method] = minimize(ackley, bounds=[(-5, 5)] * 2, method=method, seed=0,
                               population_size=40, generations=100)
    print(f"{method:>4}: fun={results[method].fun:.2e} nfev={results[method].nfev}")
```

`res.history` holds the convergence curve of each run, ready to plot (the notebook does it with matplotlib):

```python
for method, r in results.items():
    print(method, r.history[[0, 10, 50, 100]])
```

## Use a class

Each algorithm is also a class. Hyperparameters go in the constructor and the problem goes in
`.minimize()` / `.maximize()`, so the same configured optimizer can be reused:

```python
from relaxgen import DifferentialEvolution

de = DifferentialEvolution(population_size=30, generations=100, seed=0)
res = de.minimize(sphere, bounds=[(-5, 5)] * 3)
print(res.algorithm, res.fun)   # DifferentialEvolution ~0
```

## Next steps

- [Choosing an algorithm](guide/choosing-an-algorithm.md) compares the four optimizers.
- [Constraints](guide/constraints.md), [integer variables](guide/integer-variables.md) and
  [early stopping](guide/early-stopping.md) cover the optional problem features.
- The [API reference](api/optimizers.md) lists every hyperparameter with its default.
