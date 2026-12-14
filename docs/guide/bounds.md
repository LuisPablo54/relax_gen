# Bounds

## Format

`bounds` is a sequence with one `(low, high)` pair per variable, or an array of shape `(d, 2)`. The number of
pairs defines the dimension `d` of the problem.

```python
import numpy as np
from relaxgen import minimize

def sphere(x):
    return np.sum(x**2)

res = minimize(sphere, bounds=[(-5, 5)] * 4, seed=0)              # 4 variables, same range
res = minimize(sphere, bounds=[(-1, 1), (0, 10), (-100, 5)], seed=0)  # one range per variable
print(res.x)   # ~[0, 0, 0]: the second variable sits on its lower bound
```

Every solution the optimizers evaluate, and therefore `res.x`, lies inside the bounds.

## Invalid bounds

Bounds are validated before anything runs. All errors are `ValueError`:

| Problem | Example | Message starts with |
|---|---|---|
| Not a sequence of pairs | `[(0, 1), (2,)]` | `bounds must be a sequence of (low, high) pairs` |
| Empty | `[]` | `bounds must not be empty` |
| Wrong shape, e.g. a single pair | `(-5, 5)` | `bounds must have shape (d, 2)` |
| `NaN` or infinite values | `[(0, np.inf)]` | `bounds must be finite` |
| `low >= high` | `[(1, 1)]` | `each bound must satisfy low < high` |

A single pair is rejected on purpose: write `[(low, high)] * d` to repeat it.

```python
try:
    minimize(sphere, bounds=(-5, 5))
except ValueError as exc:
    print(exc)
```

## Boundary handling (DE and EDA)

Differential evolution and EDA generate candidates that can fall outside the bounds. The `boundary`
hyperparameter decides how they are repaired:

| `boundary=` | Effect |
|---|---|
| `"clip"` (default) | Move the value to the nearest bound. Fast; can pile solutions on the bounds. |
| `"reflect"` | Mirror the excess back inside the interval. Keeps diversity near the bounds. |
| `"random"` | Replace the value with a uniform random value inside the bounds. Most exploratory. |

```python
from relaxgen import EDA, DifferentialEvolution

def shifted(x):
    return np.sum((x - 4.9)**2)   # optimum close to the upper bound

for boundary in ("clip", "reflect", "random"):
    de = DifferentialEvolution(boundary=boundary, population_size=30, generations=100, seed=0)
    print(boundary, de.minimize(shifted, bounds=[(-5, 5)] * 3).fun)

eda = EDA(boundary="reflect", population_size=100, generations=100, seed=0)
print(eda.minimize(shifted, bounds=[(-5, 5)] * 3).x)   # ~[4.9, 4.9, 4.9]
```

`boundary` is also accepted by the shortcuts: `minimize(f, bounds, method="de", boundary="reflect")`.

The genetic algorithms (`GeneticAlgorithm`, `QuantumGeneticAlgorithm`) do not need it: each variable is a
binary string decoded into its interval, so every individual is always inside the bounds. Their resolution is
`(high - low) / (2**bits_per_variable - 1)`.

See [`normalize_bounds`][relaxgen.core.normalize_bounds] and [`apply_boundary`][relaxgen.core.apply_boundary]
in the [API reference](../api/core.md).
