# Objective functions and vectorization

## The contract

By default the objective function is called once per individual:

- it receives `x`, a 1-D float array of shape `(d,)` (one value per variable; shape `(1,)` for one variable);
- it returns a real scalar (a Python/NumPy number or an array of size 1);
- `NaN` and `±inf` are allowed and treated as the **worst** possible value, so they never win;
- exceptions raised by your function are not caught: they stop the run and reach your code.

```python
import numpy as np
from relaxgen import minimize

def rosenbrock(x):
    return np.sum(100 * (x[1:] - x[:-1]**2)**2 + (1 - x[:-1])**2)

res = minimize(rosenbrock, bounds=[(-2, 2)] * 2, seed=0, generations=300)
print(res.x, res.fun)   # ~[1, 1], ~0
```

Values that are undefined in part of the domain can simply return `np.inf` (or `NaN`):

```python
def safe_log(x):
    return np.log(x[0]) ** 2 if x[0] > 0 else np.inf

res = minimize(safe_log, bounds=[(-1, 3)], seed=0, population_size=20, generations=50)
print(res.x)   # ~[1]
```

## Counting evaluations

`res.nfev` counts **evaluated individuals**, not function calls: a population of 50 evaluated per individual
or in a single vectorized call adds 50 either way.

## Vectorized functions

If your function can evaluate a whole population at once, pass `vectorized=True`. It then receives a matrix
`X` of shape `(n, d)` (one row per individual) and must return an array of shape `(n,)`. This avoids one
Python call per individual and is usually much faster.

```python
def rosenbrock_vec(X):
    return np.sum(100 * (X[:, 1:] - X[:, :-1]**2)**2 + (1 - X[:, :-1])**2, axis=1)

res_loop = minimize(rosenbrock, bounds=[(-2, 2)] * 2, seed=0, generations=300)
res_vec = minimize(rosenbrock_vec, bounds=[(-2, 2)] * 2, seed=0, generations=300, vectorized=True)
print(np.allclose(res_vec.x, res_loop.x), res_vec.nfev == res_loop.nfev)   # True True
```

With the same seed, the vectorized and per-individual versions of the same function produce the same result.
A wrong output shape raises a `ValueError` that names the expected shape.

## Maximizing

`maximize` (or `.maximize()` on a class) takes the same arguments. Internally the sign is flipped, but every
value you see (`res.fun`, `res.history`, callback states) is in the scale of your function.

```python
from relaxgen import maximize

res = maximize(lambda x: np.exp(-np.sum((x - 0.5)**2)), bounds=[(-2, 2)] * 2, seed=0)
print(res.x, res.fun)   # ~[0.5, 0.5], ~1
```

## Functions that need extra data

Pass data with a closure or `functools.partial`; the optimizer only ever calls `func(x)`.

```python
from functools import partial

def weighted_distance(x, center, weights):
    return np.sum(weights * (x - center)**2)

objective = partial(weighted_distance, center=np.array([1.0, -1.0]), weights=np.array([1.0, 10.0]))
res = minimize(objective, bounds=[(-3, 3)] * 2, seed=0)
print(res.x)   # ~[1, -1]
```

See [`minimize`][relaxgen.minimize] and [`BaseOptimizer.minimize`][relaxgen.BaseOptimizer.minimize] in the
[API reference](../api/shortcuts.md).
