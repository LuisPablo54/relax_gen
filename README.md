# 🧬 RelaxGEN: Bio-inspired Optimization Library

[![PyPI Version](https://img.shields.io/pypi/v/relax-gen?color=blue)](https://pypi.org/project/relax-gen/)
[![License](https://img.shields.io/github/license/LuisPablo54/relax_gen)](https://github.com/LuisPablo54/relax_gen/blob/main/LICENSE)
[![GitHub last commit](https://img.shields.io/github/last-commit/LuisPablo54/relax_gen)](https://github.com/LuisPablo54/relax_gen/commits/main/)
[![Python Version](https://img.shields.io/badge/python-3.11+-blue.svg)]()

## 💡 What is RelaxGEN?

**RelaxGEN** is a Python library of **bio-inspired optimization algorithms** (genetic algorithms,
quantum-inspired GA, differential evolution, EDA and genetic programming) behind one simple API:
write your objective function, give the bounds of each variable, and optimize. No need to write the
algorithm from scratch.

- `minimize()` / `maximize()` shortcuts in the style of `scipy.optimize`.
- One class per algorithm, with hyperparameters in the constructor.
- Every run returns an `OptimizeResult` (`x`, `fun`, `nfev`, `history`, ...).
- Reproducible with `seed=`, silent by default (`verbose=True` to log progress).
- Only depends on NumPy.

## 🚀 Installation

```bash
pip install relax-gen
```

## Algorithms

| Class | `method=` | When to use it |
|---|---|---|
| `DifferentialEvolution` | `"de"` (default) | Continuous problems; robust first choice with few hyperparameters. Recommended for curve fitting. |
| `EDA` | `"eda"` | Continuous problems (BUMDA). Use `model="multivariate"` when variables are correlated. |
| `GeneticAlgorithm` | `"ga"` | Binary-encoded GA (tournament, ranking or roulette selection); robust when the problem structure is unknown. |
| `QuantumGeneticAlgorithm` | `"qga"` | Quantum-inspired GA; very small populations, fast convergence. |
| `SymbolicRegressor` | — | Genetic programming: discovers a mathematical expression `y = f(x0, x1, ...)` from data. |

## Quick Start

The objective function receives a 1-D array `x` with one value per variable and returns a float.

```python
import numpy as np
from relaxgen import minimize

def ackley(x):
    return (-20 * np.exp(-0.2 * np.sqrt(np.mean(x**2)))
            - np.exp(np.mean(np.cos(2 * np.pi * x))) + 20 + np.e)

res = minimize(ackley, bounds=[(-2, 2)] * 2, method="de", seed=42)
print(res.x, res.fun)   # ~[0, 0], ~0
print(res)              # full OptimizeResult
```

Using a class gives full control over the hyperparameters:

```python
from relaxgen import GeneticAlgorithm

ga = GeneticAlgorithm(population_size=60, generations=150, selection="tournament", seed=0)
res = ga.minimize(ackley, bounds=[(-2, 2)] * 2)
res.history   # best value after each generation
```

Use `.maximize(...)` (or `maximize(...)`) to maximize. If your function can evaluate a whole
population at once, pass `vectorized=True`: it then receives a matrix `X` of shape `(n, d)` and must
return an array of shape `(n,)`.

### Curve fitting

```python
import numpy as np
from relaxgen import curve_fit_objective, minimize

x = np.linspace(-2, 2, 21)
y = 1 + x - 14 * x**2 + 3 * x**3
objective = curve_fit_objective("polynomial", x, y, metric="mse")  # also "exponential", "sine"
res = minimize(objective, bounds=[(-20, 20)] * 4, population_size=60, generations=300, seed=0)
print(res.x)   # ~[1, 1, -14, 3]
```

### Symbolic regression

```python
import numpy as np
from relaxgen import SymbolicRegressor

x = np.linspace(-10, 10, 30)
model = SymbolicRegressor(population_size=200, generations=30, max_depth=4, seed=0)
model.fit(x, 2 * x + 3)
print(model.expression_)   # e.g. ((x - -3.006) + x)
y_pred = model.predict(x)
```

## What's new in 1.1

All 1.0 code keeps working and, with the same seed, gives identical results. Every new feature is
optional.

### Early stopping and callbacks

```python
import numpy as np
from relaxgen import DifferentialEvolution, minimize

def sphere(x):
    return float(np.sum(x**2))

# Stop when the target is reached, after 20 generations without improvement, or after 5000 evaluations.
de = DifferentialEvolution(population_size=30, generations=500, target=1e-8, patience=20, max_nfev=5000, seed=0)
res = de.minimize(sphere, bounds=[(-5, 5)] * 3)
print(res.status, res.nit, res.message)

# A callback receives a read-only GenerationState; returning True stops the run.
def monitor(state):
    return state.fun < 1e-3

res = minimize(sphere, bounds=[(-5, 5)] * 3, seed=0, callback=monitor)
print(res.status, res.nit)   # "callback"
```

### Constraints

Inequality constraints are written as `g(x) <= 0` and equality constraints as `h(x) == 0` (satisfied
when `|h(x)| <= eq_tol`). They are handled with Deb's feasibility rules (feasible beats infeasible,
infeasible solutions are compared by their total violation), so there is no penalty coefficient to tune.

```python
from relaxgen import minimize

res = minimize(lambda x: x[0]**2 + x[1]**2, bounds=[(-2, 2)] * 2, seed=0,
               constraints=lambda x: 1 - x[0] - x[1],          # x0 + x1 >= 1
               population_size=30, generations=100)
print(res.x, res.fun, res.feasible, res.constraint_violation)   # ~[0.5, 0.5], ~0.5, True, 0.0

res = minimize(lambda x: x[0]**2 + x[1]**2, bounds=[(-2, 2)] * 2, seed=0,
               eq_constraints=lambda x: x[0] + x[1] - 1, eq_tol=1e-4,
               population_size=30, generations=150)
print(res.feasible, res.success)
```

> **Normalize your constraints.** The violation is the sum of the constraint values in their own
> units, so a constraint measured in thousands dominates one measured in units. Divide each
> constraint by a typical scale (e.g. `g(x) = (load(x) - 5000) / 5000`) when their scales differ a lot.

### Integer variables

```python
from relaxgen import minimize

f = lambda x: (x[0] - 2.6)**2 + (x[1] + 1.4)**2 + (x[2] - 0.3)**2
res = minimize(f, bounds=[(-5, 5)] * 3, integrality=[True, True, False], seed=0,
               population_size=30, generations=100)
print(res.x)   # [3., -1., ~0.3]: integer variables are rounded within their bounds
```

### Custom operators, DE strategies and boundary handling

```python
import numpy as np
from relaxgen import DifferentialEvolution, GeneticAlgorithm

sphere = lambda x: float(np.sum(x**2))

ga = GeneticAlgorithm(crossover="two_point", selection="ranking", seed=0)   # or "uniform"

def truncation(fitness, n_parents, rng):
    """Pick parents uniformly among the best half (fitness: lower is better)."""
    best = np.argsort(fitness)[: len(fitness) // 2]
    return rng.choice(best, n_parents)

ga_custom = GeneticAlgorithm(selection=truncation, population_size=40, generations=100, seed=0)
print(ga.minimize(sphere, [(-5, 5)] * 2).fun, ga_custom.minimize(sphere, [(-5, 5)] * 2).fun)

de = DifferentialEvolution(strategy="current-to-best/1/bin", boundary="reflect", seed=0)
print(de.minimize(sphere, [(-5, 5)] * 3).fun)
```

### Multivariate EDA

```python
import numpy as np
from relaxgen import EDA, curve_fit_objective

x = np.linspace(-2, 2, 21)
y = 1 + x - 14 * x**2 + 3 * x**3 - 4 * x**4 + x**5
objective = curve_fit_objective("polynomial", x, y)
eda = EDA(model="multivariate", population_size=200, generations=300, seed=0)
print(eda.minimize(objective, [(-20, 20)] * 6).x)   # ~[1, 1, -14, 3, -4, 1]
```

If `model="multivariate"` converges prematurely, increase `covariance_scale` (e.g. `2.0`) or use DE.

### Multivariable symbolic regression and unary functions

```python
import numpy as np
from relaxgen import SymbolicRegressor

rng = np.random.default_rng(0)
X = rng.uniform(-3, 3, size=(40, 2))
y = np.sin(X[:, 0]) + X[:, 1]
model = SymbolicRegressor(function_set=("+", "-", "*", "sin"), population_size=200,
                          generations=30, max_depth=4, seed=0)
model.fit(X, y, feature_names=["angle", "offset"])
print(model.expression_)   # (offset + sin(angle))
print(model.predict(X[:3]), model.n_features_in_)
```

## Migrating from 0.4.x

Version 1.0 is a breaking release: `GEN`, `RelaxGEN` and the `relax_gen` package were removed.

| 0.4.x | 1.0 |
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

More information on the Wiki: https://github.com/LuisPablo54/relax_gen/wiki

## 🤝 Contributing
Contributions are very welcome!
Whether you want to:

- Add a new optimization algorithm
- Improve performance
- Enhance documentation
- Fix bugs
- Add new examples or benchmarks

Please follow these steps:

- Fork the repository
- Create your feature branch 
- Commit your changes 
- Push to the branch 
- Open a Pull Request

We appreciate every contribution

## 📄 License

This project is licensed under the MIT License — see the LICENSE file for details.


**Happy optimizing!**

Feel free to ⭐ the repository if you find it useful!


