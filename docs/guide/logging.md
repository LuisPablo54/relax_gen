# Verbose output and logging

RelaxGEN is **silent by default**: it never prints and emits no log records unless you ask for them.

## `verbose`

Every optimizer and `SymbolicRegressor` accept `verbose`:

| `verbose=` | Logs |
|---|---|
| `False` or `0` (default) | nothing |
| `True` | a start message, every 10 generations, the last generation and a summary |
| an int `N >= 1` | the same, every `N` generations |

```python
import numpy as np
from relaxgen import minimize

def sphere(x):
    return np.sum(x**2)

res = minimize(sphere, bounds=[(-5, 5)] * 2, seed=0, population_size=20, generations=30, verbose=10)
```

Output (on standard error):

```text
[relaxgen] DifferentialEvolution: minimizing 2 variables, population_size=20, generations=30
[relaxgen] DifferentialEvolution generation 0/30: best = 2.68446
[relaxgen] DifferentialEvolution generation 10/30: best = 0.028775
[relaxgen] DifferentialEvolution generation 20/30: best = 0.000697021
[relaxgen] DifferentialEvolution generation 30/30: best = 1.19948e-06
[relaxgen] DifferentialEvolution finished after 30 generations (max_generations): fun = 1.19948e-06, nfev = 620
```

The final message includes the stop reason (`res.status`), which is useful together with
[early stopping](early-stopping.md).

## The `"relaxgen"` logger

The messages go through the standard [`logging`](https://docs.python.org/3/library/logging.html) module, on the
logger named `"relaxgen"` at level `INFO`. When a verbose run starts:

- if neither the `"relaxgen"` logger nor the root logger has handlers, RelaxGEN adds one that writes
  `[relaxgen] message` to standard error (only once);
- if the logger's effective level is above `INFO`, it is lowered to `INFO`.

So when your application configures logging before the first verbose run, the messages follow your
configuration instead:

```python
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
res = minimize(sphere, bounds=[(-5, 5)] * 2, seed=0, population_size=20, generations=30, verbose=True)
```

You can also attach your own handler to the `"relaxgen"` logger, for example to keep the messages in memory or
send them to a file:

```python
class ListHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())

handler = ListHandler()
logger = logging.getLogger("relaxgen")
logger.addHandler(handler)
try:
    minimize(sphere, bounds=[(-5, 5)] * 2, seed=0, population_size=20, generations=30, verbose=15)
finally:
    logger.removeHandler(handler)

print(len(handler.messages))   # 5: start, generations 0, 15 and 30, summary
print(handler.messages[-1])
```

Without `verbose`, nothing reaches any handler:

```python
handler = ListHandler()
logger.addHandler(handler)
minimize(sphere, bounds=[(-5, 5)] * 2, seed=0, population_size=20, generations=30)
logger.removeHandler(handler)
print(handler.messages)   # []
```

The `verbose` parameter is documented with each class in the [API reference](../api/optimizers.md), e.g.
[`DifferentialEvolution`][relaxgen.DifferentialEvolution].
