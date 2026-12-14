# Custom operators and strategies

Every operator has a sensible default, so this page is only for when you want to tune an algorithm or plug in
your own operator. All the options are hyperparameters of the constructor, and they can also be passed to the
`minimize`/`maximize` shortcuts as keyword arguments.

## Genetic algorithm operators

[`GeneticAlgorithm`][relaxgen.GeneticAlgorithm] works on binary chromosomes (`bits_per_variable` bits per
variable). Each generation selects parents, crosses pairs of them with probability `crossover_rate`, mutates the
children bit by bit with probability `mutation_rate`, and keeps the `elitism` best individuals unchanged.

| Hyperparameter | Built-in values (default first) |
|---|---|
| `selection` | `"tournament"` (size `tournament_size=3`), `"ranking"`, `"roulette"`, or a callable |
| `crossover` | `"one_point"`, `"two_point"`, `"uniform"`, or a callable |
| `mutation` | `"bit_flip"`, or a callable |

```python
import numpy as np
from relaxgen import GeneticAlgorithm, minimize

def sphere(x):
    return np.sum(x**2)

ga = GeneticAlgorithm(selection="ranking", crossover="two_point", population_size=40, generations=100, seed=0)
print(ga.minimize(sphere, bounds=[(-5, 5)] * 3).fun)

res = minimize(sphere, bounds=[(-5, 5)] * 3, method="ga", crossover="uniform", seed=0)   # via the shortcut
```

`crossover` and `mutation` are operators, not probabilities: the probabilities are `crossover_rate` and
`mutation_rate`. Passing a number raises a `TypeError` that says so.

### Callable operators

Callables receive copies of the data and the run's `numpy.random.Generator`, which they must use for any
randomness so the run stays reproducible.

| Operator | Signature | Must return |
|---|---|---|
| `selection` | `selection(fitness, n_parents, rng)`; `fitness` has shape `(N,)`, lower is better, constraints already folded in (it may contain `inf`) | `n_parents` integer indices in `[0, N)` |
| `crossover` | `crossover(parents_a, parents_b, rng)`; two `(p, L)` arrays of 0/1 with the pairs that cross (not called when `p == 0`) | two `(p, L)` arrays of 0/1 |
| `mutation` | `mutation(children, rate, rng)`; `(n, L)` array of 0/1 and the per-bit rate | an `(n, L)` array of 0/1 |

A wrong return value raises a `ValueError` describing the expected shape.

```python
def truncation(fitness, n_parents, rng):
    """Pick parents uniformly among the best half."""
    best = np.argsort(fitness)[: len(fitness) // 2]
    return rng.choice(best, n_parents)

def uniform_swap(parents_a, parents_b, rng):
    """Swap each bit between the two parents with probability 0.5."""
    mask = rng.random(parents_a.shape) < 0.5
    return np.where(mask, parents_a, parents_b), np.where(mask, parents_b, parents_a)

def flip_one_bit(children, rate, rng):
    """Flip exactly one random bit of every child (ignores rate)."""
    out = children.copy()
    rows = np.arange(len(out))
    out[rows, rng.integers(out.shape[1], size=len(out))] ^= 1
    return out

ga = GeneticAlgorithm(selection=truncation, crossover=uniform_swap, mutation=flip_one_bit,
                      population_size=40, generations=100, seed=0)
print(ga.minimize(sphere, bounds=[(-5, 5)] * 3).fun)
```

## Differential evolution strategies

[`DifferentialEvolution`][relaxgen.DifferentialEvolution] builds a mutant vector for each individual and mixes
it with the individual (binomial crossover with probability `crossover`, default `0.9`). The mutant depends on
`strategy` and the differential weight `mutation` (`F`, default `0.8`):

| `strategy=` | Mutant | Character |
|---|---|---|
| `"rand/1/bin"` (default) | `x_r0 + F (x_r1 - x_r2)` | robust, explores well |
| `"best/1/bin"` | `x_best + F (x_r0 - x_r1)` | fast convergence, can get trapped |
| `"current-to-best/1/bin"` | `x_i + F (x_best - x_i) + F (x_r0 - x_r1)` | a balance of both |
| `"rand/2/bin"` | `x_r0 + F (x_r1 - x_r2) + F (x_r3 - x_r4)` | most exploratory; needs `population_size >= 6` |

```python
from relaxgen import DifferentialEvolution

for strategy in ("rand/1/bin", "best/1/bin", "current-to-best/1/bin", "rand/2/bin"):
    de = DifferentialEvolution(strategy=strategy, population_size=30, generations=100, seed=0)
    print(f"{strategy:>22}: {de.minimize(sphere, bounds=[(-5, 5)] * 5).fun:.2e}")
```

Candidates that leave the bounds are repaired according to `boundary` (`"clip"`, `"reflect"` or `"random"`), see
[Bounds](bounds.md).

## EDA model

[`EDA`][relaxgen.EDA] samples each generation from a normal distribution fitted to the best
`selection_ratio` fraction of the population.

- `model="univariate"` (default) uses an independent normal per variable: fast, good for separable problems.
- `model="multivariate"` fits a full covariance matrix and handles correlated variables much better (see
  [Curve fitting](curve-fitting.md)). `covariance_scale` (default `1.5`, in `[1, 3]`) inflates that covariance
  to avoid a premature collapse; increase it if the search stalls.

```python
from relaxgen import EDA

def rotated_ellipse(x):
    return (x[0] + x[1])**2 + 100 * (x[0] - x[1])**2

for model in ("univariate", "multivariate"):
    eda = EDA(model=model, population_size=60, generations=60, seed=0)
    print(model, eda.minimize(rotated_ellipse, bounds=[(-5, 5)] * 2).fun)
```

See the [optimizers API reference](../api/optimizers.md) for every hyperparameter and its valid range.
