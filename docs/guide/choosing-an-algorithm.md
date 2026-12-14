# Choosing an algorithm

All four optimizers share the same interface (`minimize`, `maximize`, `seed`, `verbose`, early stopping,
constraints, integer variables), so switching is a one-word change: `method="de"`, `"eda"`, `"ga"` or `"qga"`.
`SymbolicRegressor` solves a different problem: it searches for a formula instead of numbers.

| Algorithm | `method=` | Use it when | Key hyperparameters (default) | Evaluations per generation |
|---|---|---|---|---|
| [`DifferentialEvolution`][relaxgen.DifferentialEvolution] | `"de"` | Default choice for continuous problems; curve fitting | `population_size=50`, `generations=200`, `mutation=0.8`, `crossover=0.9`, `strategy="rand/1/bin"`, `boundary="clip"` | `population_size` |
| [`EDA`][relaxgen.EDA] | `"eda"` | Smooth continuous problems; `model="multivariate"` when variables are correlated | `population_size=100`, `generations=100`, `selection_ratio=0.5`, `model="univariate"`, `covariance_scale=1.5` | `population_size - 1` |
| [`GeneticAlgorithm`][relaxgen.GeneticAlgorithm] | `"ga"` | Unknown problem structure; custom binary operators | `population_size=50`, `generations=100`, `bits_per_variable=16`, `selection="tournament"`, `crossover="one_point"`, `elitism=1` | `population_size - elitism` |
| [`QuantumGeneticAlgorithm`][relaxgen.QuantumGeneticAlgorithm] | `"qga"` | Very small populations, fast convergence on simple landscapes | `population_size=20`, `generations=100`, `bits_per_variable=16`, `rotation_angle=0.05*pi`, `mutation_rate=0.01` | `population_size` |
| [`SymbolicRegressor`][relaxgen.SymbolicRegressor] | — | Discover an expression `y = f(x0, x1, ...)` from data | `population_size=200`, `generations=50`, `max_depth=5`, `function_set=("+", "-", "*", "/")` | — |

The initial population adds one more generation's worth of evaluations, so a full run of DE costs
`population_size * (generations + 1)` evaluations (`nfev`).

## Recommendations

- **Start with differential evolution.** It is the default, has few hyperparameters and is the most robust
  choice for continuous problems, including curve fitting.
- **Correlated variables** (e.g. the coefficients of a polynomial): try `EDA(model="multivariate")`, which
  learns the covariance between variables.
- **Unknown structure or discrete flavour**: the genetic algorithms work on a binary encoding, so the solution
  always stays inside the bounds with a resolution of `bits_per_variable` bits per variable.
- **Cheap, quick runs**: the quantum-inspired GA needs very few individuals per generation.
- **Formula discovery**: use [`SymbolicRegressor`](symbolic-regression.md).

## Comparing the methods

The fairest comparison uses the same seed and a similar budget of evaluations (`nfev`):

```python
import numpy as np
from relaxgen import minimize

def rastrigin(x):
    return 10 * x.size + np.sum(x**2 - 10 * np.cos(2 * np.pi * x))

for method in ("de", "eda", "ga", "qga"):
    res = minimize(rastrigin, bounds=[(-5.12, 5.12)] * 3, method=method, seed=1,
                   population_size=40, generations=150)
    print(f"{method:>4}: fun={res.fun:.3g} nfev={res.nfev}")
```

Results on one function and one seed say little: run several seeds before drawing conclusions.

```python
fun = [minimize(rastrigin, bounds=[(-5.12, 5.12)] * 3, seed=s, population_size=40, generations=150).fun
       for s in range(3)]
print(np.round(fun, 3))
```

All hyperparameters are documented in the [optimizers API reference](../api/optimizers.md).
