# Integer variables

Pass `integrality`, a sequence of `d` booleans, to mark which variables must take integer values. The other
variables stay continuous, so mixed-integer problems need no special setup.

```python
import numpy as np
from relaxgen import minimize

def f(x):
    return (x[0] - 2.6)**2 + (x[1] + 1.4)**2 + (x[2] - 0.3)**2

res = minimize(f, bounds=[(-5, 5)] * 3, integrality=[True, True, False], seed=0,
               population_size=30, generations=100)
print(res.x)   # [3., -1., ~0.3]
```

## How it works

Before each evaluation, the integer variables are rounded to the nearest integer **within their bounds**: for
bounds `(low, high)` the value is kept in `[ceil(low), floor(high)]`. Rounding is half-to-even (`np.rint`), so
`0.5 -> 0`, `1.5 -> 2`, `2.5 -> 2`.

The rounded values replace the original ones in the population, so `res.x`, `res.history` and callback states
always show integer values (as floats, e.g. `3.0`). Rounding does not add evaluations: `nfev` is unchanged.

It works with all four optimizers (in the genetic algorithms the decoded value is rounded).

## With constraints

Constraints receive the rounded `x`. A small integer knapsack: choose how many units (0 to 3) of four items to
take, maximizing their value with a total weight of at most 20:

```python
values = np.array([10, 13, 7, 8])
weights = np.array([5, 7, 3, 4])

res = minimize(lambda x: -values @ x, bounds=[(0, 3)] * 4, integrality=[True] * 4, seed=0,
               constraints=lambda x: (weights @ x - 20) / 20,   # normalized: weight <= 20
               population_size=40, generations=100)
print(res.x, -res.fun, weights @ res.x)   # e.g. [2. 0. 2. 1.] 42.0 20.0
```

Or the same problem written as a maximization:

```python
from relaxgen import maximize

res = maximize(lambda x: values @ x, bounds=[(0, 3)] * 4, integrality=[True] * 4, seed=0,
               constraints=lambda x: (weights @ x - 20) / 20, population_size=40, generations=100)
print(res.fun)   # 42.0
```

## Errors

| Problem | Error |
|---|---|
| Not a 1-D sequence of `d` booleans (wrong length, values other than 0/1) | `ValueError: integrality must be a 1-D sequence of d booleans` |
| An integer variable whose bounds contain no integer, e.g. `(0.2, 0.8)` | `ValueError: integer variable 0 has no integer value within its bounds` |

```python
try:
    minimize(f, bounds=[(0.2, 0.8), (0, 1), (0, 1)], integrality=[True, False, False])
except ValueError as exc:
    print(exc)   # integer variable 0 has no integer value within its bounds
```

An all-`False` `integrality` has no effect. See [`normalize_integrality`][relaxgen.core.normalize_integrality]
and [`BaseOptimizer.minimize`][relaxgen.BaseOptimizer.minimize] in the [API reference](../api/optimizers.md).
