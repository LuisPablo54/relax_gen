# Early stopping and callbacks

By default an optimizer runs for exactly `generations` generations. Four optional hyperparameters stop it
earlier; they are accepted by every optimizer class and by the `minimize`/`maximize` shortcuts.

| Hyperparameter | Stops when | `res.status` |
|---|---|---|
| `target=value` | a feasible solution reaches `value` (`<=` when minimizing, `>=` when maximizing) | `"target"` |
| `patience=k`, `tol=t` | the best value improved by at most `t` (default `0.0`) in the last `k` generations | `"stagnation"` |
| `max_nfev=n` | the next generation would exceed `n` evaluations (`nfev <= n` always holds) | `"max_nfev"` |
| `callback` | your callback returns `True` (or raises `StopIteration`) | `"callback"` |

A run that is not stopped early has `status == "max_generations"`. `res.nit` is the number of completed
generations and `res.message` describes the cause.

```python
import numpy as np
from relaxgen import minimize

def sphere(x):
    return np.sum(x**2)

res = minimize(sphere, bounds=[(-5, 5)] * 3, seed=0, generations=1000, target=1e-8)
print(res.status, res.nit, res.nfev)   # target 86 4350
print(res.message)                     # Target objective value reached.

res = minimize(sphere, bounds=[(-5, 5)] * 3, seed=0, generations=1000, max_nfev=3000)
print(res.status, res.nfev)            # max_nfev 3000
```

Several criteria can be combined; the first one that triggers wins:

```python
from relaxgen import DifferentialEvolution

de = DifferentialEvolution(population_size=30, generations=500, target=1e-8, patience=20,
                           max_nfev=5000, seed=0)
res = de.minimize(sphere, bounds=[(-5, 5)] * 3)
print(res.status, res.nit)   # target 85
```

A stopped run is a prefix of the full run with the same seed: its `history` equals the first `nit + 1` values of
the full run's `history`.

## Callbacks

A callback is called after the initial population (generation 0) and after every generation with a read-only
[`GenerationState`][relaxgen.core.GenerationState]:

| Field | Meaning |
|---|---|
| `generation` | Generation number (0 = initial population) |
| `x`, `fun` | Best solution so far and its objective value |
| `constraint_violation`, `feasible` | Violation of the best solution |
| `nfev` | Evaluations so far |
| `history` | Best-so-far values, shape `(generation + 1,)` |
| `population`, `population_fun`, `population_violation` | Current population, its values and violations |

Return `True` to stop; returning `None`/`False` continues. Other exceptions propagate to your code.

```python
def stop_below(state):
    return state.fun < 1e-3

res = minimize(sphere, bounds=[(-5, 5)] * 3, seed=0, callback=stop_below)
print(res.status, res.nit, res.fun < 1e-3)   # callback 35 True
```

Callbacks are also handy to record progress:

```python
log = []

def record(state):
    log.append((state.generation, state.nfev, float(state.population_fun.mean())))

res = minimize(sphere, bounds=[(-5, 5)] * 3, seed=0, population_size=20, generations=30, callback=record)
print(len(log), log[-1][:2])   # 31 (30, 620)
```

The arrays in the state are read-only copies: writing to them raises `ValueError`, so a callback cannot
change the run.

## Symbolic regression

[`SymbolicRegressor`][relaxgen.SymbolicRegressor] accepts `target`, `patience` and `tol` in its constructor
(applied to its penalized fitness) and a callback in `fit`, which receives a
[`RegressionState`][relaxgen.core.RegressionState] (`generation`, `expression`, `fitness`, `best_tree`, `history`).
The stop cause is in `stop_reason_` and the number of completed generations in `n_generations_`.

```python
from relaxgen import SymbolicRegressor

x = np.linspace(-3, 3, 40)
model = SymbolicRegressor(population_size=200, generations=100, max_depth=4, seed=0)
model.fit(x, x**2 + 2 * x + 1, callback=lambda state: state.fitness < 0.05)
print(model.stop_reason_, model.n_generations_)   # callback 10
```

See [`BaseOptimizer`][relaxgen.BaseOptimizer] and [Results and states](../api/results.md) in the API reference.
