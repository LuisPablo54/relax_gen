# 🧬 RelaxGEN: Bio-inspired Optimization Library

[![CI](https://github.com/LuisPablo54/relax_gen/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/LuisPablo54/relax_gen/actions/workflows/ci.yml) [![Docs](https://github.com/LuisPablo54/relax_gen/actions/workflows/docs.yml/badge.svg?branch=main)](https://luispablo54.github.io/relax_gen/) [![PyPI Version](https://img.shields.io/pypi/v/relax-gen?color=blue)](https://pypi.org/project/relax-gen/) [![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/) [![License](https://img.shields.io/github/license/LuisPablo54/relax_gen)](https://github.com/LuisPablo54/relax_gen/blob/main/LICENSE) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LuisPablo54/relax_gen/blob/main/quickstart.ipynb)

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

Requires Python 3.11+. Until version 1.1.0 is published on PyPI, install it from GitHub:

```bash
pip install "git+https://github.com/LuisPablo54/relax_gen"
```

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

Use `maximize(...)` (or `.maximize(...)`) to maximize, and `vectorized=True` when your function can evaluate a
whole population at once (a matrix `X` of shape `(n, d)` in, an array of shape `(n,)` out).

**Try it in your browser:** the [quickstart notebook](https://github.com/LuisPablo54/relax_gen/blob/main/quickstart.ipynb)
walks through the basics with plots, and runs as is in
[Google Colab](https://colab.research.google.com/github/LuisPablo54/relax_gen/blob/main/quickstart.ipynb).

## Algorithms

| Class | `method=` | When to use it |
|---|---|---|
| `DifferentialEvolution` | `"de"` (default) | Continuous problems; robust first choice with few hyperparameters. Recommended for curve fitting. |
| `EDA` | `"eda"` | Continuous problems (BUMDA). Use `model="multivariate"` when variables are correlated. |
| `GeneticAlgorithm` | `"ga"` | Binary-encoded GA (tournament, ranking or roulette selection); robust when the problem structure is unknown. |
| `QuantumGeneticAlgorithm` | `"qga"` | Quantum-inspired GA; very small populations, fast convergence. |
| `SymbolicRegressor` | — | Genetic programming: discovers a mathematical expression `y = f(x0, x1, ...)` from data. |

## What's new in 1.1

- [Early stopping and callbacks](https://luispablo54.github.io/relax_gen/guide/early-stopping/): `target`,
  `patience`/`tol`, `max_nfev`, and a `callback` that receives the state of every generation.
- [Constraints](https://luispablo54.github.io/relax_gen/guide/constraints/): inequality and equality
  constraints handled with Deb's feasibility rules, no penalty coefficient to tune.
- [Integer variables](https://luispablo54.github.io/relax_gen/guide/integer-variables/): `integrality` for
  integer and mixed-integer problems.
- [Custom operators and strategies](https://luispablo54.github.io/relax_gen/guide/custom-operators/): GA
  crossover, mutation and selection operators (built-in or your own), DE strategies, and
  [boundary handling](https://luispablo54.github.io/relax_gen/guide/bounds/) with `boundary=`.
- [Multivariate EDA](https://luispablo54.github.io/relax_gen/guide/curve-fitting/) (`model="multivariate"`)
  for correlated variables.
- [Multivariable symbolic regression](https://luispablo54.github.io/relax_gen/guide/symbolic-regression/)
  with unary functions (`sin`, `cos`, `exp`, `log`, `sqrt`, `neg`) and named features.
- Type hints shipped with the package (`py.typed`).

All 1.0 code keeps working and, with the same seed and the default options, gives results identical bit for bit on the same platform.

## 📚 Documentation

The full documentation is at **https://luispablo54.github.io/relax_gen/**:

- [User guide](https://luispablo54.github.io/relax_gen/guide/choosing-an-algorithm/)
- [API reference](https://luispablo54.github.io/relax_gen/api/)
- [Migrating from 0.4](https://luispablo54.github.io/relax_gen/migration/)
- [Changelog](https://luispablo54.github.io/relax_gen/changelog/)

## Migrating from 0.4.x

Version 1.0 is a breaking release: `GEN`, `RelaxGEN` and the `relax_gen` package were removed. The
[migration guide](https://luispablo54.github.io/relax_gen/migration/) maps every 0.4 parameter to the new API,
with before/after examples.

## 🤝 Contributing

Contributions are very welcome: new algorithms, performance improvements, documentation, examples and bug fixes.
The [contributing guide](https://github.com/LuisPablo54/relax_gen/blob/main/CONTRIBUTING.md) explains how to set up
a development environment, run the tests, linters and documentation build, and open a pull request.

## 📄 License

This project is licensed under the MIT License — see the
[LICENSE](https://github.com/LuisPablo54/relax_gen/blob/main/LICENSE) file for details.

**Happy optimizing!** Feel free to ⭐ the repository if you find it useful!
