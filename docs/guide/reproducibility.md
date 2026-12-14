# Seeds and reproducibility

Every optimizer and `SymbolicRegressor` accept `seed`:

| `seed=` | Behaviour |
|---|---|
| `None` (default) | Fresh entropy from the operating system: every run is different. |
| a non-negative `int` | Every run is reproducible. |
| a `numpy.random.Generator` | Used as is; its state advances from one run to the next. |

## Same seed, same result

With an integer seed, each call to `minimize`/`maximize`/`fit` creates a new generator from that seed, so calling
the same optimizer twice, or two optimizers with the same hyperparameters, gives identical results:

```python
import numpy as np
from relaxgen import GeneticAlgorithm, minimize

def sphere(x):
    return np.sum(x**2)

ga = GeneticAlgorithm(population_size=20, generations=20, seed=7)
a = ga.minimize(sphere, bounds=[(-5, 5)] * 2)
b = ga.minimize(sphere, bounds=[(-5, 5)] * 2)
print(np.array_equal(a.x, b.x), np.array_equal(a.history, b.history))   # True True

c = minimize(sphere, bounds=[(-5, 5)] * 2, method="ga", population_size=20, generations=20, seed=7)
print(c.fun == a.fun)   # True: the shortcut builds the same optimizer
```

!!! note "Same machine, same software"
    Exact reproducibility holds on the same machine with the same NumPy/BLAS versions. A different CPU, operating
    system or NumPy build can change the last digits of floating-point results, and in long runs this can
    occasionally change the search trajectory.

## Passing a Generator

A `numpy.random.Generator` is not reset between calls: consecutive runs continue the same random stream and are
therefore different from each other, while the whole sequence of runs stays reproducible.

```python
rng = np.random.default_rng(7)
ga = GeneticAlgorithm(population_size=20, generations=20, seed=rng)
first = ga.minimize(sphere, bounds=[(-5, 5)] * 2)
second = ga.minimize(sphere, bounds=[(-5, 5)] * 2)
print(np.array_equal(first.x, second.x))   # False
```

This is convenient for independent repetitions of an experiment:

```python
rng = np.random.default_rng(2026)
best = [minimize(sphere, bounds=[(-5, 5)] * 2, seed=rng, population_size=20, generations=30).fun
        for _ in range(5)]
print(len(best), max(best) < 1e-3)   # 5 True
```

## Independence from global state

RelaxGEN never uses Python's `random` module nor NumPy's global functions (`np.random.seed`,
`np.random.rand`, ...). Seeding or consuming those does not affect a run, and a run does not change them:

```python
import random

random.seed(0)
np.random.seed(0)
before = minimize(sphere, bounds=[(-5, 5)] * 2, seed=3, generations=20)
random.random()
np.random.rand(100)
after = minimize(sphere, bounds=[(-5, 5)] * 2, seed=3, generations=20)
print(np.array_equal(before.history, after.history))   # True
```

## Compatibility between versions

On the same platform, RelaxGEN 1.1 reproduces 1.0 **bit for bit**: with the same seed and the default values of
the new options, `x`, `fun`, `nfev`, `nit` and `history` are identical. New options that are not used never consume random numbers.
Results can still differ across NumPy versions or platforms in the last bits of floating-point operations.

See [`minimize`][relaxgen.minimize] in the [API reference](../api/shortcuts.md).
