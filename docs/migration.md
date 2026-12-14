# Migrating from 0.4

RelaxGEN 1.0 is a **breaking release**: `GEN`, `RelaxGEN` and the `relax_gen` package were removed and replaced by
one class per algorithm, the `minimize`/`maximize` shortcuts and a common
[`OptimizeResult`](api/results.md). Upgrading from 1.0 to 1.1 needs no changes (see the end of this page).

## Parameter and API mapping

| 0.4.x | 1.x |
|---|---|
| `import relax_gen` (`GEN`) / `from relaxgen import GEN, RelaxGEN` | `from relaxgen import minimize, maximize, GeneticAlgorithm, ...` |
| `GEN(funtion=f, ...)` (f receives a matrix in binary/quantum, a vector in DE) | `f(x)` with 1-D `x` of shape `(d,)`; or `vectorized=True` with `X` of shape `(n, d)` |
| `population=` | `population_size=` |
| `num_cycles=` | `generations=` |
| `i_min=, i_max=, num_variables=` | `bounds=[(i_min, i_max)] * num_variables` (per-variable bounds allowed) |
| `limits=[(lo, hi), ...]` (DE) | `bounds=[(lo, hi), ...]` |
| `optimum="max"` (default) / `"min"` | `.maximize(...)` / `.minimize(...)` (no implicit default) |
| `.binary()`, `num_genes=`, `select_mode=`, `selection_percent=`, `crossing=`, `mutation_percent=` | `GeneticAlgorithm(bits_per_variable=, selection="tournament"\|"ranking"\|"roulette", crossover_rate=, mutation_rate=)` or `method="ga"`; `selection_percent` is gone (selection operator + `elitism`) |
| `.alg_quantum()`, `num_qubits=`, `mutation_percent=` | `QuantumGeneticAlgorithm(bits_per_variable=, mutation_rate=, rotation_angle=)` or `method="qga"`; now multivariable and supports minimization |
| `.alg_de()`, `mutation_percent=` (F), `crossing=` (CR) | `DifferentialEvolution(mutation=, crossover=)` or `method="de"` |
| `.alg_eda()` with `datos=`, `model=`, `metric=`, `possibility_selection=` | `minimize(curve_fit_objective(model, x, y, metric=), bounds, method="eda", selection_ratio=)` |
| `.alg_gp()` with `datos=np.column_stack((X, Y))`, `max_depth=` | `SymbolicRegressor(max_depth=, ...).fit(X, Y)`; `.expression_`, `.predict(X)` |
| return value: array / scalar / tuple / list | always `OptimizeResult` (`res.x`, `res.fun`, `res.history`, `res.nfev`) |
| `from relaxgen.algorithms.genetic_prog import Node, protected_div` | `from relaxgen.algorithms.symbolic_regression import Node, protected_div` |
| output via `print` | silent; `verbose=True` uses the `"relaxgen"` logger |

## Before and after

### Genetic algorithm

In 0.4 the objective received the whole population as a matrix and the default was to **maximize**:

<!-- no-run -->
```python
# RelaxGEN 0.4.x
import numpy as np
from relax_gen import GEN

def ackley(values):
    x, y = values[:, 0], values[:, 1]
    return (-20 * np.exp(-0.2 * np.sqrt(0.5 * (x**2 + y**2)))
            - np.exp(0.5 * (np.cos(2 * np.pi * x) + np.cos(2 * np.pi * y))) + 20 + np.e)

model = GEN(ackley, population=300, i_min=-2, i_max=2, num_variables=2, optimum="min")
result = model.binary()
```

In 1.x the objective receives one solution `x` (or keeps the matrix with `vectorized=True`), and the direction is
explicit:

```python
import numpy as np
from relaxgen import GeneticAlgorithm

def ackley(values):
    x, y = values[:, 0], values[:, 1]
    return (-20 * np.exp(-0.2 * np.sqrt(0.5 * (x**2 + y**2)))
            - np.exp(0.5 * (np.cos(2 * np.pi * x) + np.cos(2 * np.pi * y))) + 20 + np.e)

ga = GeneticAlgorithm(population_size=300, seed=0)
res = ga.minimize(ackley, bounds=[(-2, 2)] * 2, vectorized=True)
print(res.x, res.fun)   # ~[0, 0], ~0
```

### Differential evolution

<!-- no-run -->
```python
# RelaxGEN 0.4.x
model = GEN(f, population=50, num_cycles=200, limits=[(-5, 5), (-5, 5)],
            mutation_percent=0.8, crossing=0.9, optimum="min")
best = model.alg_de()
```

```python
from relaxgen import minimize

def f(x):
    return np.sum((x - 1)**2)

res = minimize(f, bounds=[(-5, 5), (-5, 5)], method="de", population_size=50, generations=200,
               mutation=0.8, crossover=0.9, seed=0)
print(res.x)   # ~[1, 1]
```

### EDA curve fitting

<!-- no-run -->
```python
# RelaxGEN 0.4.x
model = GEN(None, datos=data, model="polynomial", metric="mse", optimum="min")
coefficients = model.alg_eda()
```

```python
from relaxgen import curve_fit_objective

x = np.linspace(-2, 2, 21)
y = 1 + 2 * x - x**2
res = minimize(curve_fit_objective("polynomial", x, y, metric="mse"), bounds=[(-5, 5)] * 3,
               method="eda", selection_ratio=0.5, seed=0)
print(np.round(res.x, 3))   # ~[1, 2, -1]
```

### Genetic programming

<!-- no-run -->
```python
# RelaxGEN 0.4.x
model = GEN(None, datos=np.column_stack((X, Y)), max_depth=4)
expression = model.alg_gp()
```

```python
from relaxgen import SymbolicRegressor

X = np.linspace(-10, 10, 30)
Y = 2 * X + 3
model = SymbolicRegressor(max_depth=4, population_size=200, generations=30, seed=0).fit(X, Y)
print(model.expression_)
```

## From 1.0 to 1.1

1.1 only adds optional features (constraints, integer variables, early stopping and callbacks, new operators,
multivariate EDA, multivariable symbolic regression). There are no breaking changes, and with the same seed and
default options the results are **identical bit for bit** to 1.0 on the same platform. One clarification: `res.nit` is now the
number of completed generations, which equals `generations` unless the run is stopped early.

See the [Changelog](changelog.md) for the full list of changes.
