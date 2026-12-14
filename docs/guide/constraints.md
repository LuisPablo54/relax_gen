# Constraints

All four optimizers accept constraints, with `minimize` and `maximize`, per individual or vectorized.

- **Inequality** constraints are functions `g(x)` that are satisfied when `g(x) <= 0`.
- **Equality** constraints are functions `h(x)` that are satisfied when `|h(x)| <= eq_tol` (default `1e-4`).

To express `x0 + x1 >= 1`, rewrite it as `1 - x0 - x1 <= 0`:

```python
import numpy as np
from relaxgen import minimize

def f(x):
    return x[0]**2 + x[1]**2

res = minimize(f, bounds=[(-2, 2)] * 2, seed=0, population_size=30, generations=100,
               constraints=lambda x: 1 - x[0] - x[1])
print(res.x, res.fun)                            # ~[0.5, 0.5], ~0.5
print(res.feasible, res.constraint_violation)    # True 0.0
```

An equality constraint, `x0 + x1 = 1`:

```python
res = minimize(f, bounds=[(-2, 2)] * 2, seed=0, population_size=30, generations=150,
               eq_constraints=lambda x: x[0] + x[1] - 1, eq_tol=1e-4)
print(res.x, res.feasible, res.success)   # ~[0.5, 0.5] True True
```

## How constraints are handled

RelaxGEN uses **Deb's feasibility rules**, so there is no penalty coefficient to tune:

1. a feasible solution always beats an infeasible one;
2. two feasible solutions are compared by their objective value;
3. two infeasible solutions are compared by their total violation.

The total violation of a solution is `sum(max(0, g_j(x))) + sum(max(0, |h_k(x)| - eq_tol))`. It is reported as
`res.constraint_violation`, and `res.violation_history` holds its value for the best solution after each
generation (next to `res.history`).

!!! warning "Normalize your constraints"
    The violation adds constraint values in their own units, so a constraint measured in thousands dominates one
    measured in units. Divide each constraint by a typical scale (e.g. `g(x) = (load(x) - 5000) / 5000`) when
    their scales differ a lot.

## Several constraints

Pass a list of functions, or one function that returns an array with one value per constraint. Both forms
below mean `x0 + x1 >= 1` **and** `x0 <= 0.3`:

```python
as_list = [lambda x: 1 - x[0] - x[1], lambda x: x[0] - 0.3]
as_array = lambda x: np.array([1 - x[0] - x[1], x[0] - 0.3])

for constraints in (as_list, as_array):
    res = minimize(f, bounds=[(-2, 2)] * 2, seed=0, population_size=30, generations=100,
                   constraints=constraints)
    print(res.x, res.feasible)   # ~[0.3, 0.7] True
```

## Vectorized constraints

With `vectorized=True` the constraints are vectorized too: they receive `X` of shape `(n, d)` and return shape
`(n,)` (one constraint) or `(n, m)` (`m` constraints).

```python
res = minimize(lambda X: np.sum(X**2, axis=1), bounds=[(-2, 2)] * 2, seed=0, vectorized=True,
               constraints=lambda X: 1 - X[:, 0] - X[:, 1], population_size=30, generations=100)
print(res.x)   # ~[0.5, 0.5]
```

## When no feasible solution exists

`res.x` is still the best solution according to Deb's rules (the one with the smallest violation), but
`res.feasible` and `res.success` are `False`:

```python
res = minimize(f, bounds=[(-2, 2)] * 2, seed=0, population_size=20, generations=30,
               constraints=[lambda x: x[0] + 1.5, lambda x: 1 - x[0]])   # x0 <= -1.5 and x0 >= 1
print(res.success, res.feasible, res.constraint_violation)   # False False 2.5
print(res.message)                                           # No feasible solution was found.
```

Constraints also work with [integer variables](integer-variables.md) (they receive the rounded `x`) and with
[early stopping](early-stopping.md) (`target` only counts feasible solutions). See
[`BaseOptimizer.minimize`][relaxgen.BaseOptimizer.minimize] and [`deb_fitness`][relaxgen.core.deb_fitness] in the
[API reference](../api/optimizers.md).
