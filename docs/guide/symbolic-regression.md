# Symbolic regression

[`SymbolicRegressor`][relaxgen.SymbolicRegressor] uses genetic programming to discover a **formula** that
explains your data, instead of fitting the parameters of a formula you chose. Candidate expressions are trees of
operators, variables and constants that evolve by crossover and mutation. Its interface follows scikit-learn:
hyperparameters in the constructor, then `fit` and `predict`.

```python
import numpy as np
from relaxgen import SymbolicRegressor

x = np.linspace(-10, 10, 30)
model = SymbolicRegressor(population_size=200, generations=30, max_depth=4, seed=0)
model.fit(x, 2 * x + 3)
print(model.expression_)   # ((x - -3.006) + x), i.e. 2x + 3.006
print(model.predict(np.array([0.0, 1.0])))
```

After `fit`:

| Attribute | Meaning |
|---|---|
| `expression_` | Best expression as a string |
| `best_tree_` | The same expression as a [`Node`][relaxgen.algorithms.Node] tree |
| `fitness_` | Its penalized fitness: mean squared error + `parsimony_coefficient` × number of nodes |
| `history_` | Best fitness after each generation, shape `(n_generations_ + 1,)` |
| `n_generations_`, `stop_reason_` | Completed generations and why the run stopped |
| `n_features_in_`, `feature_names_in_` | Number and names of the input variables |

```python
print(model.fitness_, model.n_generations_, model.history_[0] >= model.history_[-1])
```

## Function set

`function_set` lists the operators the trees may use. The default is the four protected binary operators
`("+", "-", "*", "/")` (division by a value close to 0 returns 1). The unary functions `"sin"`, `"cos"`,
`"exp"`, `"log"`, `"sqrt"` and `"neg"` are also available, all protected against invalid inputs (for example
`log` uses `|a|`, `sqrt` uses `|a|`, and `exp` is capped).

Only include the operators you expect: a smaller set means a smaller search space.

## Several variables

Pass `X` with shape `(n, k)`. Variables are called `x0, x1, ...` unless you give `feature_names`:

```python
rng = np.random.default_rng(0)
X = rng.uniform(-3, 3, size=(40, 2))
y = np.sin(X[:, 0]) + X[:, 1]

model = SymbolicRegressor(function_set=("+", "-", "*", "sin"), population_size=200, generations=30,
                          max_depth=4, seed=0)
model.fit(X, y, feature_names=["angle", "offset"])
print(model.expression_)                       # (offset + sin(angle))
print(model.n_features_in_, model.predict(X[:3]))
```

`predict` expects the same number of features as `fit`.

## Controlling complexity

GP tends to grow large expressions ("bloat"). Two hyperparameters keep them readable:

- `max_depth` (default 5, at most 12): the maximum depth of a tree.
- `parsimony_coefficient` (default `0.001`): a penalty per node added to the error. Larger values favour shorter
  expressions at the cost of accuracy.

```python
y = x**2 + 2 * x + 1
for coefficient in (0.0, 0.1):
    model = SymbolicRegressor(population_size=200, generations=30, max_depth=5,
                              parsimony_coefficient=coefficient, seed=1).fit(x, y)
    print(coefficient, model.best_tree_.get_size(), model.expression_)
```

## Early stopping

`target`, `patience` and `tol` work as for the optimizers, applied to the penalized fitness, and `fit` accepts a
callback (see [Early stopping and callbacks](early-stopping.md)):

```python
model = SymbolicRegressor(population_size=200, generations=200, max_depth=4, target=0.02, seed=0)
model.fit(x, x**2 + 2 * x + 1)
print(model.stop_reason_, model.n_generations_)   # target 43
```

## Working with the tree

`best_tree_` is a [`Node`][relaxgen.algorithms.Node]: you can evaluate it, measure it or build trees by hand.

```python
from relaxgen.algorithms import Node

tree = model.best_tree_
print(tree.get_size(), tree.get_depth(), tree.to_string())

manual = Node("+", [Node("*", [Node("x"), Node("x")]), Node(1.0)])   # x*x + 1
print(manual.to_string(), manual.evaluate(np.array([0.0, 2.0])))     # ((x * x) + 1) [1. 5.]
```

See [Symbolic regression](../api/symbolic-regression.md) in the API reference.
