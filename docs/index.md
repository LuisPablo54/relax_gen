# RelaxGEN

**Bio-inspired optimization algorithms behind one simple API.**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LuisPablo54/relax_gen/blob/main/quickstart.ipynb)

RelaxGEN is a Python library of five bio-inspired algorithms: differential evolution, an estimation of
distribution algorithm (EDA), a binary genetic algorithm, a quantum-inspired genetic algorithm and genetic
programming for symbolic regression. Write your objective function, give the bounds of each variable and optimize:

- `minimize()` / `maximize()` shortcuts in the style of `scipy.optimize`, or one class per algorithm.
- Every run returns an [`OptimizeResult`](api/results.md) with `x`, `fun`, `nfev`, `history`, ...
- Constraints, integer variables, early stopping and callbacks, all optional.
- Reproducible with `seed=`, silent by default, and NumPy is the only dependency.

## Install

```bash
pip install relax-gen
```

See [Installation](installation.md) for the development version and the optional extras.

## A first example

```python
import numpy as np
from relaxgen import minimize

res = minimize(lambda x: np.sum(x**2), bounds=[(-5, 5)] * 3, seed=0)
print(res.x, res.fun)   # ~[0, 0, 0], ~0
```

## Algorithms

| Class | `method=` | When to use it |
|---|---|---|
| `DifferentialEvolution` | `"de"` (default) | Continuous problems; robust first choice with few hyperparameters. Recommended for curve fitting. |
| `EDA` | `"eda"` | Continuous problems (BUMDA). Use `model="multivariate"` when variables are correlated. |
| `GeneticAlgorithm` | `"ga"` | Binary-encoded GA (tournament, ranking or roulette selection); robust when the problem structure is unknown. |
| `QuantumGeneticAlgorithm` | `"qga"` | Quantum-inspired GA; very small populations, fast convergence. |
| `SymbolicRegressor` | — | Genetic programming: discovers a mathematical expression `y = f(x0, x1, ...)` from data. |

[Choosing an algorithm](guide/choosing-an-algorithm.md) explains the trade-offs.

## Where to go next

- [Quickstart](quickstart.md): the basics in five minutes.
- [Quickstart notebook](https://github.com/LuisPablo54/relax_gen/blob/main/quickstart.ipynb): the same
  examples with plots; run it in your browser with the Colab badge above.
- [User guide](guide/choosing-an-algorithm.md): one page per topic (constraints, integers, early stopping,
  curve fitting, symbolic regression, custom operators, ...).
- [API reference](api/index.md): every public class and function.
- [Migrating from 0.4](migration.md): the 1.0 API is not compatible with 0.4.x.
