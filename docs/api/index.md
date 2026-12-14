# API reference

Everything a typical user needs is importable from the top-level package (`from relaxgen import ...`).
The reference is generated from the docstrings (NumPy style).

| Object | What it is | Page |
|---|---|---|
| [`minimize`][relaxgen.minimize] / [`maximize`][relaxgen.maximize] | One-call shortcuts; choose the algorithm with `method="de"`, `"eda"`, `"ga"` or `"qga"` | [Shortcuts](shortcuts.md) |
| [`METHODS`][relaxgen.api.METHODS] | Mapping from `method` names to optimizer classes | [Shortcuts](shortcuts.md) |
| [`BaseOptimizer`][relaxgen.BaseOptimizer] | Common base class: early stopping, `minimize`/`maximize` with constraints, integers and callbacks | [Optimizers](optimizers.md) |
| [`DifferentialEvolution`][relaxgen.DifferentialEvolution] | Differential evolution (`method="de"`, the default) | [Optimizers](optimizers.md) |
| [`EDA`][relaxgen.EDA] | Estimation of distribution algorithm, univariate or multivariate (`method="eda"`) | [Optimizers](optimizers.md) |
| [`GeneticAlgorithm`][relaxgen.GeneticAlgorithm] | Binary-encoded genetic algorithm with pluggable operators (`method="ga"`) | [Optimizers](optimizers.md) |
| [`QuantumGeneticAlgorithm`][relaxgen.QuantumGeneticAlgorithm] | Quantum-inspired genetic algorithm (`method="qga"`) | [Optimizers](optimizers.md) |
| [`SymbolicRegressor`][relaxgen.SymbolicRegressor] | Genetic programming: discovers an expression `y = f(X)` from data | [Symbolic regression](symbolic-regression.md) |
| [`Node`][relaxgen.algorithms.Node] | Expression tree used by `SymbolicRegressor` | [Symbolic regression](symbolic-regression.md) |
| [`OptimizeResult`][relaxgen.OptimizeResult] | Result of every optimizer run (`x`, `fun`, `nfev`, `history`, ...) | [Results and states](results.md) |
| [`GenerationState`][relaxgen.core.GenerationState] / [`RegressionState`][relaxgen.core.RegressionState] | Read-only snapshots passed to callbacks | [Results and states](results.md) |
| [`curve_fit_objective`][relaxgen.curve_fit_objective] | Builds an error function to fit a model to data | [Curve fitting](curve-fitting.md) |
| [`normalize_bounds`][relaxgen.core.normalize_bounds], [`deb_fitness`][relaxgen.core.deb_fitness], ... | Building blocks for custom operators and algorithms | [Core utilities](core.md) |
