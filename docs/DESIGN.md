# RelaxGEN — Especificación de diseño (Fase 1: 1.0.0 · Fase 2: 1.1.0 · Fase 3: docs, calidad y publicación)

Contrato único entre QA (`tests/`) e Implementación (`relaxgen/`, `pyproject.toml`, `.gitignore`, README).
Si algo no está aquí, la Implementación elige y QA **no** lo prueba. Las palabras "DEBE" son normativas.

## 1. Principios, responsabilidades y layout

> (Fase 2) Módulos nuevos `relaxgen/core/ranking.py`, `relaxgen/core/state.py`, `relaxgen/core/boundary.py` y
> exports nuevos: ver §11 y §17. `__version__ = "1.1.0"`; `relaxgen.__all__` NO cambia.

- **Núcleo (`relaxgen/core/`)**: todo lo que comparten los optimizadores: resultado, bounds, envoltura de la función
  objetivo (vectorización, conteo `nfev`, NaN/inf, min/max), semilla, validación de hiperparámetros, seguimiento del
  mejor histórico y logging. Ningún algoritmo reimplementa esto.
- **Algoritmos (`relaxgen/algorithms/`)**: solo el bucle evolutivo. Reciben un problema ya normalizado (bounds `(d, 2)`,
  objetivo interno que SIEMPRE se minimiza y opera sobre matrices `(n, d)`) y un `np.random.Generator`.
- **API atajo (`relaxgen/api.py`)**: `minimize`/`maximize` que mapean `method` → clase.
- **Utilidades (`relaxgen/utils/`)**: construcción de objetivos para ajuste de curvas.
- Aleatoriedad SOLO vía el `Generator` recibido (prohibido `random`, `np.random.seed`, `np.random.<func>` global).
- Sin `print`. Hiperparámetros **keyword-only** en todos los constructores (`def __init__(self, *, ...)`).

Layout exacto del paquete 1.0:

```
relaxgen/__init__.py                      # API pública, __version__, NullHandler
relaxgen/api.py                           # minimize, maximize, METHODS
relaxgen/core/__init__.py                 # re-exporta lo listado en §2
relaxgen/core/result.py                   # OptimizeResult
relaxgen/core/bounds.py                   # normalize_bounds
relaxgen/core/objective.py                # Objective
relaxgen/core/rng.py                      # make_rng, validate_seed
relaxgen/core/validation.py               # check_int, check_float, check_choice, check_verbose
relaxgen/core/tracking.py                 # BestTracker
relaxgen/core/log.py                      # LOGGER, setup_verbose
relaxgen/core/base.py                     # BaseOptimizer
relaxgen/algorithms/__init__.py           # re-exporta clases + Node, protected_div, OPERATORS
relaxgen/algorithms/genetic.py            # GeneticAlgorithm, decode_binary
relaxgen/algorithms/quantum.py            # QuantumGeneticAlgorithm, observe
relaxgen/algorithms/differential_evolution.py  # DifferentialEvolution
relaxgen/algorithms/eda.py                # EDA
relaxgen/algorithms/symbolic_regression.py     # SymbolicRegressor, Node, protected_div, OPERATORS
relaxgen/utils/__init__.py                # curve_fit_objective, polynomial, exponential, sine
relaxgen/utils/curve_fitting.py
```

`relaxgen/__init__.py`:

```python
__version__ = "1.0.0"
__all__ = [
    "__version__", "OptimizeResult", "BaseOptimizer",
    "GeneticAlgorithm", "QuantumGeneticAlgorithm", "DifferentialEvolution", "EDA", "SymbolicRegressor",
    "minimize", "maximize", "curve_fit_objective",
]
logging.getLogger("relaxgen").addHandler(logging.NullHandler())
```
No existen `GEN`, `RelaxGEN`, `alg_*` ni el paquete `relax_gen`.

## 2. Núcleo

### 2.1 `OptimizeResult` (`relaxgen/core/result.py`)

> (Fase 2) Campos nuevos con default (`status`, `constraint_violation`, `feasible`, `violation_history`), `nit` =
> generaciones **completadas** y mensajes nuevos: ver §11.6. Todo lo de abajo sigue vigente sin funcionalidades nuevas.

```python
@dataclass
class OptimizeResult:
    x: np.ndarray          # mejor solución, shape (d,), float64, copia propia
    fun: float             # valor objetivo en x, escala del usuario (para maximize, el valor real)
    nfev: int              # nº de individuos evaluados (no nº de llamadas)
    nit: int               # generaciones completadas (= generations)
    history: np.ndarray    # shape (nit + 1,), float64, escala del usuario
    success: bool
    message: str
    algorithm: str         # nombre de la clase, p.ej. "DifferentialEvolution"
    def __repr__(self) -> str: ...
```
- `history[0]` = mejor valor de la población inicial; `history[k]` = mejor valor **histórico** (best-so-far) tras la
  generación `k`. Longitud SIEMPRE `generations + 1`. Monótona: no creciente al minimizar, no decreciente al maximizar.
- `history[-1] == fun`. `fun` es exactamente el valor devuelto por la función para `x` (sin reevaluar; `nfev` no
  incluye evaluaciones extra).
- `success = bool(np.isfinite(fun))`; `message = "Maximum number of generations reached."` si `success`, si no
  `"No finite objective value was found."`.
- `__repr__`: multilínea, una línea por campo en el orden de arriba, alineado a la derecha estilo scipy
  (`"      x: [ 1.0e-03 ...]"`); `history` se muestra resumida (`array(shape=(151,))`). QA solo verifica que contiene
  `"fun"`, `"x"`, `"nfev"` y el nombre del algoritmo.

### 2.2 Bounds (`relaxgen/core/bounds.py`)

`normalize_bounds(bounds: ArrayLike) -> np.ndarray` → array `float64` de shape `(d, 2)`, `d >= 1`, copia nueva.
Acepta secuencia de pares `[(low, high), ...]` o array `(d, 2)`. **No** se acepta un par suelto `(low, high)` ni `dim`
(un array 1-D es error: el usuario escribe `[(low, high)] * d`). Todos los errores son `ValueError`, chequeados en este
orden, con mensajes que comienzan exactamente así (QA usa `match=` con estos prefijos):

| Condición | Mensaje (prefijo) |
|---|---|
| no convertible a array float (ragged, strings, None) | `"bounds must be a sequence of (low, high) pairs"` |
| tamaño 0 (`[]`, `np.empty((0, 2))`) | `"bounds must not be empty"` |
| `ndim != 2` o `shape[1] != 2` | `"bounds must have shape (d, 2)"` |
| algún valor NaN/inf | `"bounds must be finite"` |
| algún `low >= high` | `"each bound must satisfy low < high"` |

### 2.3 Función objetivo (`relaxgen/core/objective.py`)

> (Fase 2) Nuevos `evaluate`, `transform`, restricciones e integrality: ver §11.2. `__call__` se conserva.

```python
class Objective:
    def __init__(self, func: Callable, *, vectorized: bool = False, maximize: bool = False) -> None
    nfev: int                                   # inicia en 0
    sign: float                                 # +1.0 (minimize) / -1.0 (maximize)
    def __call__(self, X: np.ndarray) -> np.ndarray  # X (n, d) -> F (n,) float64 en escala INTERNA (minimizar)
    def to_user(self, value: float | np.ndarray) -> float | np.ndarray   # multiplica por sign
```
- Por individuo (default): llama `func(X[i].copy())` con vector 1-D shape `(d,)` (para `d = 1`, shape `(1,)`).
  El retorno `r`: si `r is None` o es complejo → `TypeError("objective function must return a real scalar")`;
  se convierte con `np.asarray(r, dtype=float)`; si `size != 1` → mismo `TypeError`. Se aceptan arrays de tamaño 1.
- `vectorized=True`: una llamada `func(X.copy())` con `X` shape `(n, d)`; si la salida es compleja
  (`np.iscomplexobj`) → `TypeError("vectorized objective must return real values")` (antes de convertir, sin
  `ComplexWarning`); `np.asarray(out, dtype=float)` DEBE tener shape `(n,)` exacta, si no
  `ValueError("vectorized objective must return an array of shape (n,), got shape <shape>")`.
- `nfev += n` por cada `__call__` (cuenta individuos).
- Valor interno = `sign * valor_usuario`. Cualquier valor de usuario no finito (NaN, +inf, −inf) se convierte en
  `+inf` interno (= peor posible, en ambas direcciones). Sin warnings. Excepciones de `func` se propagan intactas.
- En el resultado: `fun = sign * f_interno`. Si nunca hubo valor finito: `fun = +inf` (minimize) / `-inf` (maximize).

### 2.4 Semilla (`relaxgen/core/rng.py`)

`validate_seed(seed) -> seed`: `None`, `int`/`np.integer` `>= 0` (bool → `TypeError`), o `np.random.Generator`.
Otro tipo → `TypeError("seed must be None, a non-negative int or a numpy.random.Generator")`; int negativo → `ValueError`.
`make_rng(seed) -> np.random.Generator` = `np.random.default_rng(seed)`.
Contrato: el constructor guarda `self.seed` (validado); **cada** llamada a `minimize`/`maximize`/`fit` crea
`rng = make_rng(self.seed)`. Por tanto, con semilla int: misma instancia llamada dos veces, o dos instancias con los
mismos parámetros, dan resultados **idénticos** (`np.array_equal` en `x` y `history`, `fun` igual). Con un `Generator`
se usa tal cual (su estado avanza entre llamadas). Todos los algoritmos DEBEN generar la población inicial como primer
consumo del `rng`, de modo que con la misma semilla la población inicial no depende de `generations`.

### 2.5 Validación (`relaxgen/core/validation.py`)

```python
check_int(name: str, value, *, min_value: int | None = None, max_value: int | None = None) -> int
check_float(name: str, value, *, low: float | None = None, high: float | None = None,
            low_inclusive: bool = True, high_inclusive: bool = True) -> float
check_choice(name: str, value, choices: Sequence[str]) -> str
check_verbose(value) -> int        # devuelve el intervalo de log (0 = silencioso)
```
- Tipo incorrecto → `TypeError` (mensaje contiene `name`). `check_int` acepta `int`/`np.integer`, rechaza `bool` y
  `float` (incluso `10.0`). `check_float` acepta int/float/`np.number` reales, rechaza `bool`.
- Fuera de rango, NaN o elección inválida → `ValueError` (mensaje contiene `name`; para choices lista las válidas).
- Toda validación de hiperparámetros ocurre en el **constructor**.

### 2.6 Verbose (`relaxgen/core/log.py`)

`verbose: bool | int = False` en todos los constructores. `False`/`0` → silencioso; `True` → log cada 10
generaciones; `int N >= 1` → cada N; negativo → `ValueError`; otro tipo → `TypeError`.
- Logger `logging.getLogger("relaxgen")` (`LOGGER`), nivel INFO. Si `verbose`: un mensaje al iniciar, uno en cada
  generación `k` con `k % N == 0` o `k == generations`, y uno al terminar. Mensajes en inglés, formato libre.
- `setup_verbose()` se llama al iniciar una corrida con verbose: si `LOGGER` no tiene handlers distintos de
  `NullHandler` y el root logger no tiene handlers, añade un `StreamHandler(sys.stderr)` (formato
  `"[relaxgen] %(message)s"`) una sola vez; si `LOGGER.getEffectiveLevel() > INFO`, fija `LOGGER.setLevel(INFO)`.
- Por defecto: cero registros del logger `relaxgen` (a cualquier nivel) y nada en stdout/stderr.

### 2.7 Seguimiento del mejor (`relaxgen/core/tracking.py`)

> (Fase 2) `update(X, F, V=None)`, `record` devuelve `bool` (parar) y criterios de parada: ver §11.4.

```python
class BestTracker:
    def __init__(self, objective: Objective, *, name: str, generations: int, log_every: int) -> None
    x: np.ndarray | None; f: float          # mejor histórico en escala interna (inicia None, +inf)
    history: list[float]                    # escala interna
    def update(self, X: np.ndarray, F: np.ndarray) -> None   # argmin (primer índice en empates); reemplaza solo si
                                                             # F[i] < f estricto, o si x is None (primera llamada)
    def record(self, generation: int) -> None                # append(f) y log si corresponde
```
Los algoritmos llaman `update` tras cada evaluación y `record(0)` tras la población inicial y `record(k)` al final de
cada generación `k` (exactamente `generations + 1` veces).

### 2.8 `BaseOptimizer` (`relaxgen/core/base.py`)

> (Fase 2) Parámetros nuevos de constructor (`max_nfev`, `target`, `patience`, `tol`) y del problema
> (`constraints`, `eq_constraints`, `eq_tol`, `integrality`, `callback`): ver §11.1 y §11.7.

```python
class BaseOptimizer(abc.ABC):
    def __init__(self, *, population_size: int, generations: int,
                 seed: int | np.random.Generator | None = None, verbose: bool | int = False) -> None
    population_size: int; generations: int; seed; verbose
    def minimize(self, func: Callable, bounds: ArrayLike, *, vectorized: bool = False) -> OptimizeResult
    def maximize(self, func: Callable, bounds: ArrayLike, *, vectorized: bool = False) -> OptimizeResult
    @abc.abstractmethod
    def _optimize(self, objective: Objective, bounds: np.ndarray,
                  rng: np.random.Generator, tracker: BestTracker) -> None
```
Flujo de `minimize`/`maximize` (método común `_run`): `callable(func)` o `TypeError("func must be callable")` →
`normalize_bounds` → `make_rng(self.seed)` → `Objective(func, vectorized=..., maximize=...)` → `BestTracker` →
`_optimize(...)` → `OptimizeResult(x=tracker.x.copy(), fun=float(objective.to_user(tracker.f)),
nfev=objective.nfev, nit=self.generations, history=objective.to_user(np.array(tracker.history)), ...,
algorithm=type(self).__name__)`. Las subclases validan `population_size`/`generations` con sus propios mínimos.
`generations >= 1` en todos los algoritmos.

## 3. Algoritmos

> (Fase 2) Operadores, `strategy`, `boundary`, `model` y puntos de comparación con Deb: ver §12–§16.

Notación: `N = population_size`, `G = generations`, `d` = nº de variables (filas de bounds). Fitness interno `F`
(menor es mejor). Ordenaciones con `np.argsort(F, kind="stable")`.

### 3.1 `GeneticAlgorithm` (`method="ga"`) — `relaxgen/algorithms/genetic.py`

| Parámetro | Tipo | Default | Rango |
|---|---|---|---|
| `population_size` | int | 50 | `>= 2` |
| `generations` | int | 100 | `>= 1` |
| `bits_per_variable` | int | 16 | `[1, 52]` |
| `selection` | str | `"tournament"` | `"tournament"`, `"ranking"`, `"roulette"` |
| `tournament_size` | int | 3 | `[2, population_size]` (solo se valida si `selection="tournament"`) |
| `crossover_rate` | float | 0.9 | `[0, 1]` |
| `mutation_rate` | float \| None | None | `None` → `1 / (d * bits_per_variable)`; si no, `[0, 1]` |
| `elitism` | int | 1 | `[0, population_size - 1]` |
| `seed`, `verbose` | | None, False | §2.4, §2.6 |

`decode_binary(bits: np.ndarray, bounds: np.ndarray, bits_per_variable: int) -> np.ndarray`: `bits` `(n, d*b)` de
0/1 → `(n, d)`. Variable `j` usa el segmento `[j*b, (j+1)*b)`, MSB primero: `k = Σ bit_i 2^(b-1-i)`,
`x_j = low_j + (high_j - low_j) * k / (2^b - 1)`. Todo-ceros → `low_j`, todo-unos → `high_j` exactos. Bounds
individuales por variable.

Bucle (L = d·b):
1. Población inicial `rng.integers(0, 2, size=(N, L), dtype=np.uint8)`; decodificar; evaluar; `update`; `record(0)`.
2. Por generación: élites = los `elitism` mejores (copias, fitness reutilizado, **no** se reevalúan).
   `n_off = N - elitism`; se seleccionan `m = n_off + (n_off % 2)` padres con el operador de selección:
   - `tournament`: por padre, `rng.choice(N, tournament_size, replace=False)`; gana el de menor `F`.
   - `ranking`: lineal; rango `r = 0` el mejor; `p_r ∝ (N - r)`; `rng.choice(N, m, p=p)`.
   - `roulette` (válido al minimizar): `w_i = F_worst - F_i` para `F_i` finito (`F_worst` = máximo finito), `w_i = 0`
     si no finito; si `Σw <= 0` → uniforme; `rng.choice(N, m, p=w/Σw)`.
   Parejas consecutivas `(0,1), (2,3), …`: con prob. `crossover_rate` (y `L > 1`) cruce de **un punto**,
   `c = rng.integers(1, L)`, intercambiando las colas; si no, copias. Se truncan a `n_off` hijos.
   Mutación: cada bit de los hijos se invierte con prob. `mutation_rate` (nunca in-place sobre los padres).
   Evaluar hijos; nueva población = élites + hijos (tamaño SIEMPRE `N`); `update`; `record(k)`.
- `nfev = N + G * (N - elitism)`. `res.x` es el vector **decodificado** del mejor histórico.

### 3.2 `QuantumGeneticAlgorithm` (`method="qga"`) — `relaxgen/algorithms/quantum.py`

| Parámetro | Tipo | Default | Rango |
|---|---|---|---|
| `population_size` | int | 20 | `>= 1` |
| `generations` | int | 100 | `>= 1` |
| `bits_per_variable` | int | 16 | `[1, 52]` |
| `rotation_angle` | float | `0.05 * np.pi` | `(0, π/4]` |
| `mutation_rate` | float | 0.01 | `[0, 1]` |
| `seed`, `verbose` | | None, False | |

Cada qubit es un ángulo θ ∈ [0, π/2] con α = cos θ, β = sin θ; P(bit = 1) = sin²θ. Inicio θ = π/4 (P = 0.5).
`observe(theta: np.ndarray, rng: np.random.Generator) -> np.ndarray` (uint8): `(rng.random(theta.shape) < np.sin(theta)**2)`.
Bucle (L = d·b, decodificación con `decode_binary` de §3.1, multivariable con bounds por variable):
1. θ = π/4 `(N, L)`; observar; decodificar; evaluar; `update` (guardando también los **bits** del mejor); `record(0)`.
2. Por generación: rotación hacia el mejor histórico `b*`: donde `bits_ij != b*_j`, θ_ij += `rotation_angle` si
   `b*_j == 1`, −= si `b*_j == 0`; clip θ a `[0.05, π/2 − 0.05]`. Mutación: cada qubit, con prob. `mutation_rate`,
   se reinicia a θ = π/4 (restaura la superposición; NO invierte probabilidades). Observar, decodificar, evaluar,
   `update`, `record(k)`.
- Respeta min/max vía `Objective`. `nfev = N * (G + 1)`.

### 3.3 `DifferentialEvolution` (`method="de"`) — `relaxgen/algorithms/differential_evolution.py`

| Parámetro | Tipo | Default | Rango |
|---|---|---|---|
| `population_size` | int | 50 | `>= 4` |
| `generations` | int | 200 | `>= 1` |
| `mutation` (F) | float | 0.8 | `(0, 2]` |
| `crossover` (CR) | float | 0.9 | `[0, 1]` |
| `seed`, `verbose` | | None, False | |

DE/rand/1/bin síncrono:
1. Población `rng.uniform(low, high, size=(N, d))`; evaluar; `update`; `record(0)`.
2. Por generación, para cada `i` (todas las pruebas se construyen desde la población de la generación anterior):
   `r1, r2, r3` distintos entre sí y de `i` (p.ej. `rng.choice(N - 1, 3, replace=False)` y sumar 1 a los `>= i`);
   `v = x_r1 + F (x_r2 − x_r3)`; `j_rand = rng.integers(d)`; `mask = rng.random(d) < CR`; `mask[j_rand] = True`;
   `u = where(mask, v, x_i)`; **clip** a bounds. Evaluar las `N` pruebas en un solo `objective(U)`.
   Reemplazo si `F(u_i) <= F(x_i)`. `update`; `record(k)`.
- `nfev = N * (G + 1)` (una evaluación por prueba). Con `crossover=0` cada prueba cambia exactamente 1 coordenada.

### 3.4 `EDA` (`method="eda"`, BUMDA continuo) — `relaxgen/algorithms/eda.py`

| Parámetro | Tipo | Default | Rango |
|---|---|---|---|
| `population_size` | int | 100 | `>= 4` |
| `generations` | int | 100 | `>= 1` |
| `selection_ratio` | float | 0.5 | `(0, 1]` |
| `min_sigma` | float | 1e-6 | `(0, 0.5]`, fracción del ancho de cada bound |
| `seed`, `verbose` | | None, False | |

Optimizador general (ya no recibe datos). `width = high − low`.
1. Población uniforme en bounds; evaluar; `update`; `record(0)`.
2. Por generación: `k = min(N, max(2, ceil(selection_ratio * N)))`; élite = los `k` mejores **con F finito**.
   Si hay menos de 2 finitos: muestrear `N − 1` individuos uniformes en bounds (reinicio). Si no, pesos BUMDA
   `w_i = (F_thr − F_i) + 1`, `F_thr = max F de la élite`; `μ = Σ w x / Σ w`; `σ² = Σ w (x − μ)² / Σ w`;
   `σ = clip(sqrt(σ²), min_sigma * width, width / 2)`; muestrear `N − 1` de `Normal(μ, σ)` y **clip** a bounds.
   Nueva población = mejor histórico (`tracker.x`, fitness reutilizado) + los `N − 1` nuevos. Evaluar solo los
   nuevos; `update`; `record(k)`.
- `nfev = N + G * (N − 1)`. Garantía (corrige bug): `res.fun == func(res.x)` (la `x` se guarda junto a su fitness).

### 3.5 `SymbolicRegressor` (programación genética) — `relaxgen/algorithms/symbolic_regression.py`

No hereda de `BaseOptimizer` (es un estimador) y no está en `method=`; usa `validate_seed`/`make_rng`, `check_*` y
el logger igual que los demás.

```python
class SymbolicRegressor:
    def __init__(self, *, population_size: int = 200, generations: int = 50, max_depth: int = 5,
                 tournament_size: int = 3, crossover_rate: float = 0.9, mutation_rate: float = 0.1,
                 parsimony_coefficient: float = 0.001, constant_range: tuple[float, float] = (-5.0, 5.0),
                 seed: int | np.random.Generator | None = None, verbose: bool | int = False) -> None
    def fit(self, X: ArrayLike, y: ArrayLike) -> "SymbolicRegressor"
    def predict(self, X: ArrayLike) -> np.ndarray        # shape (n,), float64
    def __str__(self) -> str                             # expression_ si está ajustado; si no repr por defecto
    # Atributos tras fit:
    best_tree_: Node; expression_: str; fitness_: float; history_: np.ndarray; n_features_in_: int  # = 1
```
Rangos: `population_size >= 2`; `generations >= 1`; `max_depth` en `[1, 12]`; `tournament_size` en
`[2, population_size]`; `crossover_rate`, `mutation_rate` en `[0, 1]`; `parsimony_coefficient >= 0`;
`constant_range` par de floats finitos con `low < high` (si no, `ValueError`; si no es par de números, `TypeError`).
- `X`: shape `(n,)` o `(n, 1)`; otra forma → `ValueError` (multivariable es Fase 2; los nombres de la API no cambiarán).
  (Fase 2) `X` `(n, k)` permitido y `function_set`: ver §16.
  `y`: `(n,)`; `len(y) != n`, `n == 0`, o valores no finitos en X/y → `ValueError`.
- `predict` antes de `fit` → `RuntimeError("This SymbolicRegressor instance is not fitted yet")`. Aplica la misma
  validación de forma a X.
- Fitness = `MSE(pred, y) + parsimony_coefficient * tree.get_size()`; predicción con algún no finito → `+inf`.
- `history_`: mejor fitness histórico (penalizado), longitud `generations + 1`, no creciente. `fitness_ == history_[-1]`.
- Inicialización: ramped half-and-half; por individuo `depth = rng.integers(1, max_depth + 1)`, método `"full"` o
  `"grow"` con prob. 0.5 (en grow, cada nodo con profundidad restante > 0 es terminal con prob. 0.3). Terminal:
  `'x'` con prob. 0.5, si no constante `rng.uniform(*constant_range)`. Operador uniforme sobre `OPERATORS`.
- Generación: elitismo de 1 (mejor histórico copiado); resto por torneo (`rng.choice(N, tournament_size,
  replace=False)`), parejas; cruce con prob. `crossover_rate` = intercambio de subárboles en nodos elegidos
  uniformemente (raíz incluida); mutación con prob. `mutation_rate` por hijo = reemplazar un nodo uniforme por un árbol
  aleatorio `grow` de profundidad `rng.integers(0, max_depth // 2 + 1)`. **Límite de profundidad**: si tras cruce o
  mutación `depth() > max_depth`, el hijo se sustituye por la copia de su padre (antes del operador).
  Tamaño de población SIEMPRE `N`. La población evaluada es la que evoluciona (corrige bug).
- La población inicial se genera como primer consumo del `rng` (§2.4).

`Node` es **pública** (`relaxgen.algorithms.symbolic_regression.Node`, re-exportada en `relaxgen.algorithms`):

```python
OPERATORS: dict[str, Callable] = {"+": np.add, "-": np.subtract, "*": np.multiply, "/": protected_div}
def protected_div(a, b):  # a / b donde |b| > 1e-3, si no 1.0; vectorizada (np.where), escalar → float
class Node:
    def __init__(self, value: str | float, children: list["Node"] | None = None) -> None
    value; children: list[Node]
    def evaluate(self, x: float | np.ndarray) -> float | np.ndarray
    def copy(self) -> "Node"                  # copia profunda
    def to_string(self) -> str                # binarios "(a + b)"; constantes f"{v:.4g}"; variable "x"
    def get_size(self) -> int
    def get_depth(self) -> int                # hoja = 0
    def get_all_nodes(self) -> list["Node"]   # preorden, raíz primero
```
- `evaluate`: constante → `float(v)` si `x` escalar, `np.full(np.shape(x), float(v))` si array; `'x'` → `x`;
  operador → aplica `OPERATORS` con `np.errstate(all="ignore")` (sin penalización 1e10; overflow da inf/nan que el
  fitness trata como `+inf`). Valor desconocido → `ValueError`.
- Cambios vs 0.4: módulo renombrado (`genetic_prog` → `symbolic_regression`); `TERMINALS` y `alg_gp` eliminados;
  nuevo `get_depth`; constantes se formatean con `.4g`. `protected_div(10, 0) == 1`, `protected_div(10, 1e-4) == 1`.

## 4. API atajo (`relaxgen/api.py`)

> (Fase 2) Firma ampliada: ver §17.1. `METHODS` no cambia.

```python
METHODS: dict[str, type[BaseOptimizer]] = {
    "de": DifferentialEvolution, "eda": EDA, "ga": GeneticAlgorithm, "qga": QuantumGeneticAlgorithm}
def minimize(func, bounds, method: str = "de", *, vectorized: bool = False,
             seed: int | np.random.Generator | None = None, verbose: bool | int = False,
             **options) -> OptimizeResult
def maximize(func, bounds, method: str = "de", *, vectorized=False, seed=None, verbose=False, **options) -> OptimizeResult
```
- Equivale a `METHODS[method.lower()](seed=seed, verbose=verbose, **options).minimize(func, bounds, vectorized=...)`.
- `method` no string → `TypeError`; desconocido → `ValueError("Unknown method 'xyz'. Valid methods: 'de', 'eda', 'ga', 'qga'")`
  (se valida antes que `options`). Opción desconocida → `TypeError` (el del constructor keyword-only).
- Default `"de"`: el más robusto para problemas continuos con pocos hiperparámetros (verificado: esfera 3D ~1e-14 y
  ajuste polinómico grado 5 MSE ~3e-5 con tamaños pequeños).

## 5. Ajuste de curvas (`relaxgen/utils/curve_fitting.py`)

```python
def polynomial(x: np.ndarray, params: np.ndarray) -> np.ndarray   # Σ params[i] * x**i (cualquier longitud >= 1)
def exponential(x, params) -> np.ndarray                         # a * exp(b * x); exactamente 2 parámetros
def sine(x, params) -> np.ndarray                                # a * sin(b * x + c); exactamente 3 parámetros
def curve_fit_objective(model: str | Callable[[np.ndarray, np.ndarray], np.ndarray],
                        x: ArrayLike, y: ArrayLike, *, metric: str = "mse") -> Callable[[np.ndarray], float]
```
- `model`: `"polynomial" | "exponential" | "sine"` o callable `model(x, params) -> y_pred`. String desconocido →
  `ValueError` listando válidos; ni string ni callable → `TypeError`.
- `metric`: `"mse" | "rmse" | "mae"` → si no `ValueError`.
- `x`, `y` 1-D float de igual longitud `>= 1` y finitos → si no `ValueError`.
- Devuelve `objective(params) -> float` no vectorizado (para `minimize`). Nº de parámetros incorrecto para
  exponential/sine → `ValueError` al llamar. `y_pred` no finito → devuelve `inf` (lo trata el núcleo).

## 6. Migración 0.4.x → 1.0

| 0.4.x | 1.0 |
|---|---|
| `from relax_gen import GEN` / `from relaxgen import GEN, RelaxGEN` | `from relaxgen import minimize, maximize, GeneticAlgorithm, ...` |
| `GEN(funtion=f, ...)` (f recibe matriz en binary/quantum, vector en DE) | `f(x)` con `x` 1-D `(d,)`; o `vectorized=True` con `X (n, d)` |
| `population=` | `population_size=` |
| `num_cycles=` | `generations=` |
| `i_min=, i_max=, num_variables=` | `bounds=[(i_min, i_max)] * num_variables` (bounds por variable permitidos) |
| `limits=[(lo, hi), ...]` (DE) | `bounds=[(lo, hi), ...]` |
| `optimum="max"` (default) / `"min"` | `.maximize(...)` / `.minimize(...)` (sin default implícito) |
| `.binary()`, `num_genes=`, `select_mode=`, `selection_percent=`, `crossing=`, `mutation_percent=` | `GeneticAlgorithm(bits_per_variable=, selection="tournament"\|"ranking"\|"roulette", crossover_rate=, mutation_rate=)` o `method="ga"`; `selection_percent` desaparece (selección por operador + `elitism`) |
| `.alg_quantum()`, `num_qubits=`, `mutation_percent=` | `QuantumGeneticAlgorithm(bits_per_variable=, mutation_rate=, rotation_angle=)` o `method="qga"`; ahora multivariable y respeta min |
| `.alg_de()`, `mutation_percent=` (F), `crossing=` (CR) | `DifferentialEvolution(mutation=, crossover=)` o `method="de"` |
| `.alg_eda()` con `datos=`, `model=`, `metric=`, `possibility_selection=` | `minimize(curve_fit_objective(model, x, y, metric=), bounds, method="eda", selection_ratio=)` |
| `.alg_gp()` con `datos=np.column_stack((X, Y))`, `max_depth=` | `SymbolicRegressor(max_depth=, ...).fit(X, Y)`; `.expression_`, `.predict(X)` |
| retorno: array / escalar / tupla / lista | siempre `OptimizeResult` (`res.x`, `res.fun`, `res.history`, `res.nfev`) |
| `from relaxgen.algorithms.genetic_prog import Node, protected_div` | `from relaxgen.algorithms.symbolic_regression import Node, protected_div` |
| salida por `print` | silencioso; `verbose=True` usa el logger `"relaxgen"` |

## 7. Empaquetado

> (Fase 2) `version = "1.1.0"`; nada más cambia en `pyproject.toml`.
> (Fase 3) `pyproject.toml` final completo: ver §23 (sustituye a este bloque).

`pyproject.toml` final (secciones relevantes):
```toml
[project]
name = "relax-gen"
version = "1.0.0"
description = "Bio-inspired optimization algorithms (GA, quantum GA, DE, EDA, genetic programming) with a simple API"
readme = "README.md"
requires-python = ">=3.11"
dependencies = ["numpy>=1.24"]

[project.optional-dependencies]
test = ["pytest>=7"]

[tool.setuptools]
license-files = ["LICENSE"]

[tool.setuptools.packages.find]
include = ["relaxgen*"]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = [".", "tests"]
```
(`[build-system]`, `authors`, `[project.urls]` se mantienen; se elimina `packages = [...]`.)
`requires-python >= 3.11`: se mantiene el valor ya publicado; es lo único que podemos verificar (entorno 3.13) y
permite `tomllib` en tests. El README debe decir "Python 3.11+".
Borrar: `relax_gen/`, `relax_gen.egg-info/` (git rm), `build/` (no versionado), `relaxgen/gen.py`,
`relaxgen/algorithms/binary.py`, `relaxgen/algorithms/diff_evolution.py`, `relaxgen/algorithms/genetic_prog.py`
(`eda.py` y `quantum.py` se reescriben in situ). Tests viejos `tests/test_*.py` se reemplazan (QA). `tests/data.csv` se
conserva. `.gitignore` ya ignora `build/` y `*.egg-info/`.

## 8. Contrato para QA

Layout (nombres de archivo únicos; sin `__init__.py` en `tests/`):
```
tests/conftest.py               # fixtures (p.ej. data_csv_path = Path(__file__).parent / "data.csv")
tests/benchmarks.py             # sphere, rastrigin, ackley, bump_1d, heat_exchanger (importable: `from benchmarks import sphere`)
tests/core/test_result.py  tests/core/test_bounds.py  tests/core/test_objective.py
tests/core/test_seed.py    tests/core/test_validation.py  tests/core/test_verbose.py
tests/algorithms/test_genetic.py  tests/algorithms/test_quantum.py  tests/algorithms/test_differential_evolution.py
tests/algorithms/test_eda.py      tests/algorithms/test_symbolic_regression.py
tests/test_api.py  tests/test_curve_fitting.py  tests/test_packaging.py  tests/test_regressions.py
```
Benchmarks no vectorizados toman `x` 1-D; incluir también una versión vectorizada de `sphere` para `vectorized=True`.

Presupuesto: suite completa < 60 s; cada test < 3 s; semilla fija en todo test estocástico. Tolerancias calibradas
con prototipos (márgenes amplios):

| Caso | Configuración | Aserción |
|---|---|---|
| esfera 3D `[-5.12, 5.12]` | DE 40×150 | `fun < 1e-2` |
| esfera 3D | GA 60×150 (16 bits) | `fun < 1e-2` |
| esfera 3D | QGA 20×200 | `fun < 1e-2` |
| esfera 3D | EDA 50×100 | `fun < 1e-4` |
| Ackley 2D `[-2, 2]` minimizar | GA 60×150, QGA 20×200 | `abs(x) < 0.1` todas, `fun < 0.5` |
| `bump_1d` (test_binary) maximizar en `[(-2, 2)]` | GA 50×100, QGA 20×100 | `x ≈ 0.395 ± 0.05`, `fun > 1.9` |
| intercambiador 5 var, maximizar | DE 40×100 | `fun >= 0.65` y `fun == heat_exchanger(x)` |
| polinomio grado 5 (`data.csv`), bounds `[(-20, 20)] * 6` | DE 60×300 | `fun < 1e-2` |
| idem | EDA 200×300 | `fun < 20` (BUMDA univariado converge peor en coeficientes correlados) |
| `y = 2x + 3`, `x = linspace(-10, 10, 30)` | GP 200×30, `max_depth=4` | `mean((predict(x) - y)**2) < 0.1 * var(y)` |
| `y = x² + 2x + 1 (+ruido)` | GP 200×30 | idem (R² > 0.9) |

Nota: los coeficientes reales de `data.csv` son `[1, 1, −14, 3, −4, 1]`; los bounds viejos `[-10, 10]` excluían el
óptimo.

Propiedades genéricas para cada algoritmo de `METHODS` (parametrizar): `res.x.shape == (d,)`, dentro de bounds;
`len(res.history) == generations + 1`; monotonía de history; `history[-1] == res.fun`; `res.fun == func(res.x)`
(función determinista); `nfev` según la fórmula de §3; reproducibilidad con semilla int (dos llamadas, dos instancias);
`maximize(f).fun == -minimize(lambda x: -f(x)).fun` con misma semilla (exacto: la escala interna coincide);
`vectorized=True` da el mismo resultado (`np.allclose` en `x` y `fun`) que el modo por individuo con misma semilla; NaN devuelto en parte del
espacio no rompe y nunca es elegido si hay finitos; silencio por defecto (`capsys` vacío y `caplog` sin registros).

Tests de regresión obligatorios (`tests/test_regressions.py`, uno o más por bug del brief):
1. Empaquetado: `setuptools.find_packages(root, include=["relaxgen*"])` contiene `relaxgen.core`,
   `relaxgen.algorithms`, `relaxgen.utils`; `tomllib` lee `version == "1.0.0" == relaxgen.__version__`,
   `dependencies == ["numpy>=1.24"]`, sin clave `packages` fija; no existen los directorios `relax_gen/` ni
   `relax_gen.egg-info/`. Opcional (marcar `@pytest.mark.slow`, skip si falla la importación de `setuptools`/`wheel`):
   `pip wheel . --no-deps --no-build-isolation -w tmp_path` y verificar que el zip contiene
   `relaxgen/algorithms/differential_evolution.py` y no `relax_gen/`. (No requiere red.)
2. GP: con misma semilla `fitness_` con `generations=30` ≤ con `generations=1`, y `history_[-1] < history_[0]` (elegir
   semilla donde se cumpla); reproducible aunque se cambie `random.seed(...)` global entre llamadas;
   `population_size=2, tournament_size=2` funciona; `best_tree_.get_depth() <= max_depth`.
3. GA: `crossover_rate=0.3` con 30 generaciones no falla y `nfev == N + G*(N - elitism)`; `selection="roulette"`
   minimizando esfera mejora (`history[-1] < history[0]`) y `res.fun == res.history.min()`; `selection="bogus"` →
   `ValueError` en el constructor; bounds distintos por variable `[(0, 1), (10, 20)]` respetados;
   `decode_binary` con todo-ceros/todo-unos da `low`/`high`.
4. QGA: `minimize` encuentra el mínimo (no el máximo) de `bump_1d`; funciona con `d = 3`; `observe(np.full((200, 200),
   np.pi/4), rng).mean()` en `[0.48, 0.52]`; `observe` con θ = π/2 − 0.05 da media > 0.99.
5. EDA: `res.fun == func(res.x)`; optimiza una función arbitraria (esfera) sin datos.
6. DE: `population_size=3` → `ValueError`; `population_size=4` funciona; `nfev == N*(G+1)`; con `crossover=0.0` la
   esfera mejora; `d` se infiere de bounds (5 variables).
7. API vieja eliminada: `not hasattr(relaxgen, "GEN")`, `not hasattr(relaxgen, "RelaxGEN")`.

Además: `minimize(..., method="xyz")` → `ValueError` con `"Valid methods"`; `minimize(..., population_sizee=5)` →
`TypeError`; validación de cada hiperparámetro (un caso `TypeError` y uno `ValueError` por clase); bounds según §2.2;
retorno no escalar → `TypeError`; forma vectorizada incorrecta → `ValueError`; `func` no callable → `TypeError`.

## 9. Decisiones abiertas (con default elegido)

1. **`requires-python`**: se mantiene `>=3.11` (verificable). Alternativa: bajar a 3.9/3.10 en Fase 3 con CI matricial.
2. **Manejo de bounds en DE/EDA**: clip (simple; favorece óptimos en la frontera). Alternativa: reflexión, en Fase 2
   como opción.
3. **`verbose` añade un `StreamHandler`** si no hay logging configurado (para que `verbose=True` "simplemente funcione").
   Alternativa más purista: solo emitir por logging y documentar `logging.basicConfig(level=logging.INFO)`.
4. **Nombres `mutation`/`crossover` en DE vs `mutation_rate`/`crossover_rate` en GA/QGA/GP**: se siguen los del brief
   (estilo scipy para DE) aunque difieran; unificar sería otra ruptura.
5. **EDA univariado** converge mal en problemas con variables correlacionadas (ajuste polinómico): se documenta que DE
   es el recomendado para ajuste de curvas. Un EDA con covarianza completa sería Fase 2.

---

# FASE 2 — RelaxGEN 1.1.0 (extensibilidad y adaptabilidad)

## 10. Principios y compatibilidad

- **Compatibilidad bit a bit.** Con los defaults nuevos (o con `constraints`/`eq_constraints` vacíos, `integrality`
  `None` o todo `False`, `callback=None`), `x`, `fun`, `nfev`, `nit` e `history` son **idénticos** a 1.0 (comparación
  con `==`) para los 4 optimizadores y `SymbolicRegressor` con 1 variable. Reglas DEBE:
  1. Una funcionalidad desactivada **no consume** el `rng` y no cambia el orden de los consumos de 1.0.
  2. Sin restricciones `V is None` en todo el núcleo y cada helper de §11.3 cae **exactamente** en la operación de 1.0
     (`np.argsort(F, kind="stable")`, `np.argmin(F)`, `F_trial <= F`, la misma matriz `F` sin copiar).
  3. Sin integrality, `Objective.transform(X)` devuelve el mismo objeto `X`.
  4. Los defaults nuevos reproducen 1.0: `crossover="one_point"`, `mutation="bit_flip"`, `strategy="rand/1/bin"`,
     `boundary="clip"`, `model="univariate"`, `function_set=("+", "-", "*", "/")`.
- **Responsabilidades**: las reglas de Deb, la integralidad, las restricciones, la parada y el callback viven en el núcleo
  (§11). Los algoritmos solo: (a) llaman `objective.evaluate`, (b) llaman `objective.transform` antes de evaluar,
  (c) comparan con los helpers de §11.3, (d) hacen `if tracker.record(k): return`.
- `relaxgen.__all__` no cambia (los tipos nuevos se importan de `relaxgen.core`). `__version__ = "1.1.0"`.

## 11. Núcleo (Fase 2)

### 11.1 Parámetros del problema

`BaseOptimizer.minimize` / `maximize` (mismo orden en ambos; todo keyword-only salvo `func`, `bounds`):

```python
def minimize(self, func: Callable, bounds: ArrayLike, *, vectorized: bool = False,
             constraints: Callable | Sequence[Callable] | None = None,
             eq_constraints: Callable | Sequence[Callable] | None = None,
             eq_tol: float = 1e-4,
             integrality: ArrayLike | None = None,
             callback: Callable[[GenerationState], bool | None] | None = None) -> OptimizeResult
```
Orden de validación en `_run` (todo antes de crear el `rng`): `func` callable → `normalize_bounds` →
`normalize_constraints(constraints, "constraints")` → `normalize_constraints(eq_constraints, "eq_constraints")` →
`check_float("eq_tol", eq_tol, low=0.0)` + finito (`ValueError` si inf) → `normalize_integrality(integrality, bounds)` →
`callback` `None` o callable, si no `TypeError("callback must be callable")`.

### 11.2 `Objective` (Fase 2)

```python
class Objective:
    def __init__(self, func, *, vectorized=False, maximize=False,
                 constraints: tuple[Callable, ...] = (), eq_constraints: tuple[Callable, ...] = (),
                 eq_tol: float = 1e-4, integrality: np.ndarray | None = None,
                 bounds: np.ndarray | None = None) -> None
    has_constraints: bool        # len(constraints) + len(eq_constraints) > 0
    def evaluate(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]   # (F, V); V None si no hay restricciones
    def __call__(self, X: np.ndarray) -> np.ndarray                             # = evaluate(X)[0] (compat 1.0)
    def transform(self, X: np.ndarray) -> np.ndarray                            # redondeo de enteros (§13)
    def to_user(self, value): ...                                               # sin cambios
```
- `evaluate`: primero la función objetivo para todo el lote (como 1.0, `nfev += n`), después cada restricción en el
  orden dado. `nfev` NO cuenta evaluaciones de restricciones.
- Restricción de desigualdad `g`: factible si `g(x) <= 0`. Igualdad `h`: factible si `|h(x)| <= eq_tol`.
  Por individuo: `g(x_i.copy())` → `np.asarray(r, dtype=float).ravel()` (escalar o 1-D de `m >= 1` valores);
  `None`, complejo o no convertible → `TypeError("constraint function must return real values")`.
  Vectorizado (mismo flag que el objetivo): `g(X.copy())` → shape `(n,)` o `(n, m)`; otra →
  `ValueError("vectorized constraint must return an array of shape (n,) or (n, m), got shape <shape>")`.
- Violación total por individuo (escala independiente de min/max):
  `V_i = Σ_j max(0, g_j) + Σ_k max(0, |h_k| − eq_tol)`; cualquier NaN/±inf en las restricciones de `i` → `V_i = +inf`.
  `V` es float64 `(n,)`, `>= 0`. Factible ⇔ `V_i == 0`.
- `normalize_constraints(value, name) -> tuple[Callable, ...]` (`relaxgen/core/objective.py`): `None` → `()`;
  callable → `(value,)`; secuencia (list/tuple) de callables → tupla (vacía permitida = sin restricciones); otro →
  `TypeError(f"{name} must be a callable or a sequence of callables")`.

### 11.3 Comparación con reglas de Deb (`relaxgen/core/ranking.py`)

Orden de Deb: factible ≺ infactible; entre infactibles, menor `V`; entre factibles, menor `F` interno.

```python
def deb_fitness(F: np.ndarray, V: np.ndarray | None) -> np.ndarray
def best_index(F: np.ndarray, V: np.ndarray | None) -> int
def better_or_equal(F1, V1, F2, V2) -> np.ndarray      # bool, elemento a elemento
```
- `deb_fitness`: `V is None` → devuelve **el mismo objeto** `F`. Si no, escalar sin coeficientes (Deb 2000):
  `f_max` = máximo de `F` entre los factibles con `F` finito (0.0 si no hay); `S = where(V == 0, F, f_max + V)`.
  Propiedad: ordenar `S` respeta el orden de Deb (todo infactible queda detrás de todo factible).
- `best_index`: `V is None` → `int(np.argmin(F))`; si no `int(np.lexsort((F, V))[0])` (primer índice en empates).
- `better_or_equal`: `V1 is None` (y `V2 is None`) → `F1 <= F2`; si no `(V1 < V2) | ((V1 == V2) & (F1 <= F2))`.
- Uso obligatorio por algoritmo (cada comparación de 1.0 se sustituye así; con `V None` es idéntico):

| Algoritmo | Punto de comparación | 1.1 |
|---|---|---|
| GA | élite, torneo, ranking, ruleta, `selection` callable | sobre `S = deb_fitness(F, V)` en lugar de `F` |
| GA | élites conservan `F` y `V` | se concatenan `F[elite]` y `V[elite]` (si `V` no es None) |
| QGA | mejor histórico (bits para la rotación) | `tracker` (lexicográfico); sin otra comparación |
| DE | reemplazo | `better_or_equal(F_trial, V_trial, F, V)` |
| DE | `x_best` de las estrategias `best/*`, `current-to-best/*` | `best_index(F, V)` de la población al inicio de la generación |
| EDA | élite (finitos) y pesos BUMDA | `S = deb_fitness(F, V)`; élite = `order[np.isfinite(S[order])][:k]`, `w = S_thr − S + 1` |
| EDA | mejor reinsertado | `tracker.x`, `tracker.f`, `tracker.v` |
| Todos | mejor histórico | `BestTracker.update(X, F, V)` (§11.4) |

### 11.4 `BestTracker` (Fase 2) y criterios de parada

```python
class BestTracker:
    def __init__(self, objective, *, name, generations, log_every,
                 callback=None, max_nfev: int | None = None, evals_per_generation: int = 0,
                 target: float | None = None, patience: int | None = None, tol: float = 0.0) -> None
    x; f; index                         # como 1.0
    v: float                            # violación del mejor (inicia +inf; 0.0 si V is None)
    history: list[float]; violation_history: list[float]
    nit: int                            # última generación registrada
    status: str                         # inicia "max_generations"
    def update(self, X, F, V=None) -> None
    def record(self, generation: int) -> bool    # True ⇒ el algoritmo debe terminar YA
```
- `update` con `V None`: exactamente 1.0 (y `v = 0.0`). Con `V`: `i = best_index(F, V)`; reemplaza si
  `x is None` o `V[i] < v` o (`V[i] == v` y `F[i] < f`). `index` como en 1.0.
- `record(k)`, en este orden: (1) `history.append(f)`, `violation_history.append(v)`, `nit = k`, log como 1.0;
  (2) si hay `callback`: construir `GenerationState` y llamarlo; si devuelve un valor verdadero (`bool(ret)`) o lanza
  `StopIteration` → `status = "callback"`, `return True` (otras excepciones se propagan);
  (3) `target` (escala de usuario): si `v == 0` y `to_user(f) <= target` (minimize) / `>= target` (maximize) →
  `"target"`; (4) `patience`: si `k >= patience`, con `f_old = history[k − patience]`, `v_old = violation_history[k − patience]`:
  estancado si `v == v_old` y `mejora <= tol`, donde `mejora = 0.0 if f_old == f else f_old − f` → `"stagnation"`;
  (5) si `k < generations` y `max_nfev` y `objective.nfev + evals_per_generation > max_nfev` → `"max_nfev"`;
  si ninguno, `return False`. En `k == generations` nunca se cambia `status` salvo por (2)–(4).
- Los algoritmos llaman `if tracker.record(k): return` para `k = 0` (tras la población inicial) y cada generación.
  Consecuencias: `nit` = generaciones completadas; `len(history) == nit + 1`; una corrida detenida en `nit` tiene
  `history` (y `x` del mejor) iguales al prefijo `[:nit + 1]` de la corrida completa con la misma semilla;
  `nfev <= max_nfev` siempre.
- `evals_per_generation` lo da cada algoritmo (`BaseOptimizer._evals_per_generation()`, §11.7): GA `N − elitism`,
  QGA `N`, DE `N`, EDA `N − 1`.

### 11.5 Callback (`relaxgen/core/state.py`)

```python
@dataclass(frozen=True)
class GenerationState:
    generation: int                 # 0 = población inicial
    x: np.ndarray                   # mejor histórico (escala de búsqueda, enteros redondeados)
    fun: float                      # escala de usuario
    constraint_violation: float
    feasible: bool
    nfev: int
    history: np.ndarray             # escala de usuario, shape (generation + 1,)
    population: np.ndarray          # último X pasado a tracker.update, (n, d)
    population_fun: np.ndarray      # escala de usuario, (n,)
    population_violation: np.ndarray   # (n,), ceros sin restricciones
```
Todos los arrays son copias con `flags.writeable = False`. Solo se construye si hay callback (no consume `rng`).
Para `SymbolicRegressor`: `RegressionState(generation: int, expression: str, fitness: float, best_tree: Node (copia),
history: np.ndarray)`, mismo módulo, mismas reglas de retorno.

### 11.6 `OptimizeResult` (Fase 2)

Campos de 1.0 sin cambios + (al final, con default, para que la construcción manual de 1.0 siga funcionando):
```python
    status: str = "max_generations"     # "max_generations" | "max_nfev" | "target" | "stagnation" | "callback"
    constraint_violation: float = 0.0   # V del mejor
    feasible: bool = True               # constraint_violation == 0
    violation_history: np.ndarray | None = None   # en resultados de optimizadores: shape (nit + 1,) (ceros sin restricciones)
```
- `nit` = generaciones completadas (`tracker.nit`). `history`, `violation_history`: longitud `nit + 1`.
- `success = isfinite(fun) and feasible`. `message`: si `fun` no finito → `"No finite objective value was found."`;
  si no factible → `"No feasible solution was found."`; si no, según `status`:
  `"Maximum number of generations reached."` · `"Maximum number of function evaluations reached."` ·
  `"Target objective value reached."` · `"No improvement greater than tol in the last {patience} generations."` ·
  `"Stopped by callback."`.
- Monotonía: sin restricciones igual que 1.0. Con restricciones lo monótono es el par lexicográfico
  (`violation_history`, `history` interno); `history` sola puede empeorar al pasar de infactible a factible.
- `__repr__`: añade líneas `status`, `constraint_violation`, `feasible` (resto igual).

### 11.7 `BaseOptimizer` (Fase 2)

```python
def __init__(self, *, population_size, generations, seed=None, verbose=False,
             max_nfev: int | None = None, target: float | None = None,
             patience: int | None = None, tol: float = 0.0) -> None
def _evals_per_generation(self) -> int     # default population_size; GA y EDA lo sobrescriben
```
Validación (constructor): `max_nfev` `None` o int `>= population_size` (`check_int`); `target` `None` o real finito
(`TypeError` si no es real, `ValueError` si NaN/inf); `patience` `None` o int `>= 1`; `tol` real `>= 0` y finito.
Todas las subclases aceptan y reenvían estos 4 parámetros. Los criterios desactivados no cambian nada (§10).
`_run`: crea `Objective(...)` con los parámetros de §11.1, `BestTracker` con los criterios, llama `_optimize` y arma
el resultado con `nit = tracker.nit`, `status`, `constraint_violation = tracker.v`, `feasible = tracker.v == 0`,
`violation_history = np.array(tracker.violation_history)`. Si verbose, se loguea el motivo de parada.

## 12. Restricciones (semántica de usuario)

- Funcionan en los 4 optimizadores, por individuo y vectorizado, con `minimize` y `maximize`, con integrality (las
  restricciones reciben el `x` redondeado) y con callback (`GenerationState.constraint_violation`).
- `res.x` es el mejor según Deb aunque sea infactible (`success=False`, `feasible=False`). `target` solo se
  considera alcanzado con un mejor factible.
- Sin coeficientes de penalización. La violación suma valores de restricciones en sus unidades: el usuario debe
  normalizarlas si tienen escalas muy distintas (documentar en README).
- `eq_tol` solo afecta a `eq_constraints`.

## 13. Variables enteras (`integrality`)

`normalize_integrality(integrality, bounds) -> np.ndarray | None` (`relaxgen/core/bounds.py`):
- `None` → `None`. Si no, `np.asarray(integrality)`; DEBE ser 1-D de longitud `d` con dtype bool o enteros en {0, 1};
  si no → `ValueError("integrality must be a 1-D sequence of d booleans")`. Todo `False` → `None` (sin efecto).
- Para cada `j` entera: si `ceil(low_j) > floor(high_j)` →
  `ValueError(f"integer variable {j} has no integer value within its bounds")`.
- `Objective.transform(X)`: copia de `X` con `X[:, j] = clip(np.rint(X[:, j]), ceil(low_j), floor(high_j))` para cada
  `j` entera (half-to-even). Se aplica antes de evaluar, y el `X` transformado es el que se guarda en la población,
  el `tracker` y `res.x` (lamarckiano). En GA/QGA el genotipo binario no cambia; se transforma el `X` decodificado.
- Puntos de llamada: DE (población inicial y `U` tras `boundary`), EDA (inicial y muestras tras `boundary`),
  GA/QGA (tras `decode_binary`). `nfev` no cambia. `res.x[j]` es un float con valor entero exacto.

## 14. Operadores personalizables y `boundary`

### 14.1 `GeneticAlgorithm` (parámetros nuevos)

| Parámetro | Tipo | Default | Valores |
|---|---|---|---|
| `selection` | str \| callable | `"tournament"` | + callable `selection(fitness, n_parents, rng) -> ndarray` |
| `crossover` | str \| callable | `"one_point"` | `"one_point"`, `"two_point"`, `"uniform"`, callable |
| `mutation` | str \| callable | `"bit_flip"` | `"bit_flip"`, callable |

Tipo inválido → `TypeError`; para `crossover`/`mutation` numéricos el mensaje DEBE decir
`"crossover must be a str or a callable; use crossover_rate for the probability"` /
`"mutation must be a str or a callable; use mutation_rate for the per-bit probability"`. String desconocido →
`ValueError` listando válidos. `tournament_size` solo se valida si `selection == "tournament"`.
Orden de consumo del `rng` por generación (fijo): selección → `cross = rng.random(n_pairs) < crossover_rate` →
operador de cruce → operador de mutación.
- `two_point`: si `L > 1`, `c = np.sort(rng.integers(1, L, size=(n_pairs, 2)), axis=1)`; se intercambian los bits
  `c0 <= j < c1` de las parejas con `cross` (cortes iguales ⇒ sin intercambio). `L == 1` ⇒ sin cruce, sin consumo.
- `uniform`: `swap = cross[:, None] & (rng.random((n_pairs, L)) < 0.5)`.
- Callables (reciben copias; valores 0/1; se convierten a `uint8`):
  - `selection(fitness: ndarray (N,), n_parents: int, rng) -> ndarray (n_parents,)` de enteros en `[0, N)`.
    `fitness = deb_fitness(F, V)` (interno, menor es mejor, puede tener `inf`). Si no →
    `ValueError("selection callable must return n_parents integer indices in [0, population_size)")`.
  - `crossover(parents_a: ndarray (p, L), parents_b: ndarray (p, L), rng) -> tuple[ndarray, ndarray]`, llamado una vez
    por generación solo con las `p = cross.sum()` parejas que cruzan (no se llama si `p == 0`). Si no →
    `ValueError("crossover callable must return two arrays of shape (p, L) with values 0/1")`.
  - `mutation(children: ndarray (n_off, L), rate: float, rng) -> ndarray (n_off, L)`; `rate` = tasa efectiva. Si no →
    `ValueError("mutation callable must return an array of shape (n_off, L) with values 0/1")`.

### 14.2 `DifferentialEvolution`: `strategy` y `boundary`

| Parámetro | Default | Valores |
|---|---|---|
| `strategy` | `"rand/1/bin"` | `"rand/1/bin"`, `"best/1/bin"`, `"current-to-best/1/bin"`, `"rand/2/bin"` |
| `boundary` | `"clip"` | `"clip"`, `"reflect"`, `"random"` |

`"rand/2/bin"` exige `population_size >= 6` (`ValueError` en el constructor; mensaje contiene `"rand/2/bin"`).
Índices: la misma matriz que 1.0, `r = argsort(rng.random((N, N − 1)), axis=1)[:, :5]` (`:3` en 1.0 es equivalente:
mismas columnas iniciales y mismo consumo); `r += r >= rows[:, None]`. `b = best_index(F, V)` al inicio de la generación.
- rand/1: `x_r0 + F(x_r1 − x_r2)` · best/1: `x_b + F(x_r0 − x_r1)` · current-to-best/1:
  `x_i + F(x_b − x_i) + F(x_r0 − x_r1)` · rand/2: `x_r0 + F(x_r1 − x_r2) + F(x_r3 − x_r4)`.
- Luego `j_rand`, `mask` (igual que 1.0), `U = where(mask, V, X)` → `apply_boundary` → `transform` → `evaluate`.

`apply_boundary(X, bounds, mode, rng) -> np.ndarray` (`relaxgen/core/boundary.py`), mismo para DE y EDA:
- `clip`: `np.clip(X, low, high)` (1.0, sin `rng`).
- `reflect`: reflexión periódica exacta, sin `rng`: `w = high − low`; `y = np.mod(X − low, 2w)`;
  `y = where(y > w, 2w − y, y)`; `X' = low + y` (dentro de bounds para cualquier exceso).
- `random`: `R = rng.uniform(low, high, size=X.shape)` (siempre la matriz completa); `X' = where(fuera, R, X)`.
- Modo inválido → `ValueError` en el constructor (`check_choice("boundary", ...)`).

### 14.3 `EDA`: `boundary`
Mismos valores y helper; se aplica a las `N − 1` muestras antes de `transform`. Default `"clip"` = 1.0.

## 15. EDA multivariante

Parámetros nuevos de `EDA`: `model: str = "univariate"` (`"univariate"` | `"multivariate"`) y
`covariance_scale: float = 1.5` en `[1, 3]` (se valida siempre, solo se usa en multivariante).
Multivariante, por generación (élite, pesos `w` y reinicio uniforme si `< 2` finitos idénticos al univariado):
1. `μ = w @ E / Σw`; `D = E − μ`; `C = covariance_scale · (w[:, None] · D).T @ D / Σw + diag((min_sigma · width)²)`.
2. Tope por variable: `s = sqrt(diag C)`; `c = minimum(1, (width / 2) / s)`; `C = C · outer(c, c)`.
3. `Lc = np.linalg.cholesky(C)`; si `LinAlgError`, reintentar con `C + diag((min_sigma·width)²) · 10^j`, `j = 1..6`;
   si sigue fallando, `Lc = diag(sqrt(diag C))`. Determinista, sin `rng`.
4. `X_new = μ + rng.standard_normal((N − 1, d)) @ Lc.T` → `apply_boundary` → `transform`.
`covariance_scale > 1` contrarresta el colapso prematuro de la covarianza (prototipo: con 1.0, la esfera con óptimo
en (4.9,…) en `[-5, 5]⁵` se estanca en ~2; con 1.5 llega a ~1e-10). Mejora el ajuste polinómico: MSE ~1e-8 vs ~5.

## 16. GP multivariable y `function_set`

### 16.1 Nodos y operadores (`relaxgen/algorithms/symbolic_regression.py`)
```python
OPERATORS            # sin cambios: los 4 binarios de 1.0
UNARY_OPERATORS: dict[str, Callable] = {"sin": np.sin, "cos": np.cos, "exp": protected_exp,
                                        "log": protected_log, "sqrt": protected_sqrt, "neg": np.negative}
def protected_exp(a):   # exp(minimum(a, 100.0))
def protected_log(a):   # log(|a|) donde |a| > 1e-3, si no 0.0
def protected_sqrt(a):  # sqrt(|a|)
```
(escalar → float, array → array; con `np.errstate(all="ignore")`). Re-exportar todos en `relaxgen.algorithms`.
- Variables: `"x"` (alias de la columna 0) y `"x{j}"` (`j` sin ceros a la izquierda).
- `Node.evaluate(x)`: si `np.ndim(x) == 2` (`(n, k)`): `"x"`/`"x0"` → `x[:, 0]`, `"xj"` → `x[:, j]` (`j >= k` →
  `ValueError(f"variable 'x{j}' is out of range for {k} features")`), constante → `np.full(n, v)`. Si `x` es escalar o 1-D:
  comportamiento 1.0; `"x0"` ≡ `"x"`; `"xj"` con `j >= 1` → mismo `ValueError` con `k = 1`.
  Operador con nº de hijos distinto de su aridad → `ValueError(f"operator {op!r} expects {a} operand(s), got {m}")`.
  Valor desconocido → `ValueError` (1.0).
- `to_string(feature_names: Sequence[str] | None = None)`: unarios `f"{op}({hijo})"` (p.ej. `"neg(x)"`); con nombres,
  `"x"` → `names[0]`, `"xj"` → `names[j]`.

### 16.2 `SymbolicRegressor` (Fase 2)
Constructor: `+ function_set: Sequence[str] = ("+", "-", "*", "/")`, `target: float | None = None`,
`patience: int | None = None`, `tol: float = 0.0` (mismas reglas de §11.7, `target` sobre `fitness_` penalizado:
para si `best_fitness <= target`). `function_set`: secuencia no vacía de strings únicos de `OPERATORS ∪
UNARY_OPERATORS` (un `str` suelto o no-strings → `TypeError`; vacío, repetido o desconocido → `ValueError`).
Los operadores se eligen de `list(function_set)` en el orden dado (`ops[rng.integers(len(ops))]`, como 1.0) y se
crean `aridad` hijos.

```python
def fit(self, X, y, *, feature_names: Sequence[str] | None = None,
        callback: Callable[[RegressionState], bool | None] | None = None) -> SymbolicRegressor
```
- `X`: `(n,)` ⇒ `k = 1`; `(n, k)`, `k >= 1`; `ndim > 2` → `ValueError("X must have shape (n,) or (n, k)")`.
  Resto de validaciones de y/finitud como 1.0.
- Terminal variable: `k == 1` → `Node("x")` (sin consumo extra, = 1.0); `k > 1` → `Node(f"x{rng.integers(k)}")`,
  sorteado después del `rng.random() < 0.5` de 1.0. Con `k == 1` se evalúa con `X` 1-D (bit a bit 1.0).
- `feature_names`: `None` → `("x",)` si `k == 1`, si no `("x0", …)`. Si se da: `k` strings no vacíos y únicos
  (`TypeError` si no son strings, `ValueError("feature_names must contain k unique non-empty strings")`).
- Atributos nuevos: `n_features_in_ = k`, `feature_names_in_: tuple[str, ...]`, `n_generations_` (completadas),
  `stop_reason_` (`"max_generations"` | `"target"` | `"stagnation"` | `"callback"`). `expression_ =
  best_tree_.to_string(feature_names_in_)`; `len(history_) == n_generations_ + 1`.
- `predict(X)`: `k == 1` acepta `(n,)` o `(n, 1)`; `k > 1` exige `(n, k)`; si no
  `ValueError(f"X has {m} features, but SymbolicRegressor was fitted with {k} features")` (`(n,)` cuenta como 1).
- Callback y parada: como §11.4 pero sobre `fitness` (sin `max_nfev`, sin restricciones); `record` en generación 0 y
  cada generación; detener antes de construir la siguiente generación.

## 17. API, exports, empaquetado, README

### 17.1 Atajos
```python
def minimize(func, bounds, method="de", *, vectorized=False, seed=None, verbose=False,
             constraints=None, eq_constraints=None, eq_tol=1e-4, integrality=None, callback=None,
             **options) -> OptimizeResult      # maximize: misma firma
```
Los parámetros del problema se pasan a `.minimize/.maximize`; `options` (incluidos `max_nfev`, `target`, `patience`,
`tol`, `strategy`, `boundary`, `model`, `covariance_scale`, `crossover`, `mutation`, …) al constructor. `METHODS` sin
cambios. Orden: validar `method` → construir (valida options) → correr (valida problema).

### 17.2 Exports
- `relaxgen.core` añade: `GenerationState`, `RegressionState`, `deb_fitness`, `best_index`, `better_or_equal`,
  `apply_boundary`, `normalize_integrality`, `normalize_constraints`.
- `relaxgen.algorithms` añade: `UNARY_OPERATORS`, `protected_exp`, `protected_log`, `protected_sqrt`.
- `relaxgen.__all__` igual que 1.0. `pyproject.toml`: solo `version = "1.1.0"`.
- README: sección "What's new in 1.1" con un ejemplo por funcionalidad (callback/early stopping, restricciones,
  enteros, operadores/strategy/boundary, EDA multivariante, GP multivariable con `sin`) y nota de normalización de
  restricciones. Los ejemplos DEBEN ejecutarse tal cual.
  (Fase 3) README reestructurado y ejemplos movidos a la documentación: ver §26.1.

## 18. Contrato para QA (Fase 2)

Layout nuevo (nombres únicos; los archivos de 1.0 se conservan):
```
tests/data/golden_v1_0.json         tests/data/make_golden_v1_0.py   # script, no se colecciona
tests/test_compat_v1_0.py
tests/core/test_ranking.py  tests/core/test_stopping.py  tests/core/test_callback.py
tests/core/test_constraints.py  tests/core/test_integrality.py  tests/core/test_boundary.py
tests/algorithms/test_ga_operators.py  tests/algorithms/test_de_strategies.py
tests/algorithms/test_eda_multivariate.py  tests/algorithms/test_gp_multivariate.py
tests/test_api_phase2.py
```

**Golden 1.0.** `make_golden_v1_0.py` usa SOLO la API 1.0 y se ejecuta con
`git worktree add /tmp/rg10 d8e1914 && PYTHONPATH=/tmp/rg10:tests python tests/data/make_golden_v1_0.py`
(imprime/escribe `tests/data/golden_v1_0.json`; documentar el comando en el docstring). JSON con `json.dump`
(floats con `repr`, round-trip exacto); solo casos con valores finitos. Por caso: `x`, `fun`, `nfev`, `nit`, `history`
(o `expression`, `fitness`, `history` para GP). Casos (tamaños pequeños, todos < 0.2 s):
1. Cada `method` de `METHODS`: `minimize(sphere, [(-5.12, 5.12)] * 3, population_size=10, generations=15)` con
   seeds 0 y 123; `maximize(bump_1d, [(-2, 2)])` seed 1; `sphere_vectorized` con `vectorized=True` seed 0.
2. GA: `selection` ∈ {tournament, ranking, roulette} × seed 0, `bits_per_variable=8`, `elitism=0`,
   `mutation_rate=0.05` (ackley 2D).
3. DE: `heat_exchanger` maximize, 20×20, seed 0. EDA: `curve_fit_objective("polynomial", data.csv)` 6 variables
   `[(-20, 20)]`, 30×20, seed 0. QGA: ackley 2D 10×20 seed 0.
4. GP: `y = 2x + 3` (`linspace(-10, 10, 30)`) 30×5, `max_depth=3`, seed 0; cuadrática con `X` `(n, 1)` seed 7.
`test_compat_v1_0.py` re-ejecuta cada caso en 1.1 con los defaults y compara con `==`/`np.array_equal` (sin
tolerancia). Además, cada caso se repite pasando explícitamente los defaults nuevos (`crossover="one_point"`,
`strategy="rand/1/bin"`, `boundary="clip"`, `model="univariate"`, `function_set=("+","-","*","/")`,
`constraints=[]`, `integrality=[False]*d`, `callback=lambda s: None`) y debe dar lo mismo.

Presupuesto: suite completa < 90 s; cada test < 3 s; semillas fijas. Tolerancias (calibradas con prototipos en
`scratchpad/arch2/`, margen amplio; QA elige semilla donde se cumpla si el valor observado está cerca del límite):

| Caso | Configuración | Aserción |
|---|---|---|
| polinomio `data.csv`, `[(-20, 20)] * 6` | EDA `model="multivariate"` 200×300 | `fun < 1e-4` (obs. 1e-9–2e-8) |
| esfera 5D óptimo 4.9 en `[(-5, 5)] * 5` | EDA multivariante 100×100 | `fun < 0.05` (obs. 5e-11–2e-2) |
| g06: `f=(x0−10)³+(x1−20)³`, `g1=−(x0−5)²−(x1−5)²+100`, `g2=(x0−6)²+(x1−5)²−82.81`, bounds `[(13,100),(0,100)]` | DE 50×300 | `feasible`, `abs(fun + 6961.81388) < 0.1` (obs. 8/8 semillas) |
| `min x0²+x1²`, `g = 1 − x0 − x1`, `[(-2, 2)] * 2` | GA 60×150; DE 30×100; EDA 50×100 | `feasible`; GA y EDA `fun < 0.55`, DE `abs(fun − 0.5) < 1e-3` |
| `min x0²+x1²`, `h = x0 + x1 − 1`, `eq_tol=1e-4` | DE 30×150 | `feasible`, `abs(fun − 0.5) < 1e-3` |
| `(x0−2.6)²+(x1+1.4)²+(x2−0.3)²`, `[(-5,5)]*3`, `integrality=[1,1,0]` | DE 30×100, EDA 50×100, GA 40×100, QGA 20×200 | `x[:2] == [3, −1]` exacto; DE/EDA `abs(fun − 0.32) < 1e-3`; GA `fun < 0.33`; QGA `fun < 0.5` (obs. 0.32–0.41) |
| esfera 5D óptimo 4.9 | DE 30×150 × cada strategy × cada boundary | `fun < 1e-2` (obs. ≤ 5e-2 solo best/1+clip → usar `< 0.1` para ese par) |
| `y = x0·x1 + x0`, `X ~ U(-3, 3)` (40×2, `default_rng(0)`) | GP 200×30, `max_depth=4` | `mse < 0.1·var(y)` (exacto en 3/4 semillas) |
| `y = sin(x) + x`, `x = linspace(-3, 3, 40)` | GP 200×30, `max_depth=4`, `function_set` + `"sin","cos"` | `mse < 1e-6`; sin `sin` el MSE es > 0.1 |

Tests obligatorios por funcionalidad:
- **A. Parada/callback**: cada criterio produce su `status`/`message`; `nit < generations`; `len(history) == nit + 1`;
  prefijo idéntico a la corrida completa; `nfev <= max_nfev` y fórmula de `nfev` con `nit`; callback recibe
  generaciones `0..nit` consecutivas, arrays de solo lectura, `fun` en escala de usuario (maximize);
  `StopIteration` detiene; excepción distinta se propaga; `callback=1` → `TypeError`; validación de los 4 parámetros
  (`max_nfev < population_size` → `ValueError`); `target` con maximize usa `>=`; GP: callback, `target`, `patience`.
- **B. Restricciones**: helpers de §11.3 con casos a mano (factible vs infactible, empates, `V None` ≡ 1.0);
  por individuo vs vectorizado dan el mismo resultado; restricción que devuelve `(m,)`; `NaN` en restricción ⇒
  `V = inf`; infactible total ⇒ `success False`, `message "No feasible solution was found."`; con maximize;
  `violation_history` no creciente; monotonía lexicográfica; errores de §11.2 (tipo, forma, `eq_tol` negativo).
- **C. Enteros**: `res.x[j]` entero exacto dentro de `[ceil(low), floor(high)]`; la función solo ve enteros en esas
  posiciones (registrar llamadas); errores de §13; todo `False` ≡ 1.0; con restricciones.
- **D. Operadores**: cada crossover/strategy/boundary corre, respeta bounds y `nfev`; callables válidos se usan
  (p.ej. selección que siempre devuelve 0 ⇒ población converge) y retornos inválidos dan los `ValueError` de §14.1;
  `crossover=0.5` en GA → `TypeError` con `"crossover_rate"`; `rand/2/bin` con N=5 → `ValueError`;
  `apply_boundary` reflect/random dejan todo dentro de bounds y `clip`/`reflect` no consumen `rng`.
- **E. EDA multivariante**: tolerancias de la tabla; `covariance_scale` fuera de `[1, 3]` → `ValueError`; d=1 funciona.
- **F. GP**: multivariable, `feature_names` en `expression_`, `n_features_in_`, `predict` con k incorrecto,
  `function_set` inválido, nodos unarios (`evaluate`, `to_string`, aridad errónea), `protected_*` en 0 y negativos.
- **Compat**: `test_compat_v1_0.py` (arriba).

Tests de 1.0 invalidados (inevitables, se actualizan en este PR; ninguno más):
1. `tests/test_api.py::test_public_api` — `__version__ == "1.0.0"` → `"1.1.0"` (`__all__` no cambia).
2. `tests/test_regressions.py::test_pyproject_version_and_dependencies` — versión `"1.1.0"`.
3. `tests/test_packaging.py` (aserción `relaxgen.__version__ == "1.0.0"`, línea ~98) — `"1.1.0"`.
4. `tests/algorithms/test_symbolic_regression.py::test_fit_invalid_data` — el caso `np.zeros((5, 2))` pasa a ser
   válido (k = 2): se elimina de la lista y se cubre en `test_gp_multivariate.py`.

## 19. Decisiones abiertas (Fase 2, con default elegido)

1. **Nombres `crossover`/`mutation` del GA** (operadores) coinciden con los de DE (floats): se siguen el brief; el
   mensaje de `TypeError` orienta a `crossover_rate`/`mutation_rate`. Alternativa: `crossover_operator`.
2. **Integralidad lamarckiana** (el `x` redondeado se guarda en la población). Alternativa baldwiniana (solo se
   redondea al evaluar) conserva más diversidad en DE/EDA; no fue necesaria en los prototipos.
3. **Violación sin normalizar** (suma en unidades de cada restricción). Alternativa: normalizar por el máximo de la
   población; cambia el orden de Deb entre infactibles y se deja para más adelante.
4. **`covariance_scale = 1.5`** por defecto en EDA multivariante (calibrado: 1.0 colapsa, 2.0 pierde precisión).
   Cerrada tras la revisión: sensible a la semilla (esfera con óptimo en 4.9: 7/8 semillas ~1e-10, 1/8 ~0.9 por
   colapso prematuro); se documenta subir a 2.0 o usar DE. Escalado adaptativo de la varianza: Fase 3.
5. **`patience` sobre el mejor histórico** con `tol` absoluto. Alternativa: `tol` relativo (`rtol`) en el futuro.
6. **GP sin `max_nfev`** (no tiene `nfev` en 1.0); solo callback, `target` y `patience`.
7. **El callback se llama también en la generación 0**, lo que permite `nit = 0` (p.ej. `target` alcanzado por la
   población inicial).
8. **Restricción que devuelve un array vacío** (cerrada): no aporta violación (`V_i` suma vacía = 0), útil con
   listas de restricciones generadas dinámicamente. Documentado en el docstring de `minimize`.

---

# FASE 3 — Documentación, calidad y publicación (1.1.0)

## 20. Principios, alcance y propiedad de archivos

- **Cero cambios de comportamiento.** La versión sigue siendo `1.1.0`. API pública, firmas, mensajes de error y
  resultados numéricos NO cambian: `tests/test_compat_v1_0.py` y la suite completa DEBEN seguir en verde. Las
  correcciones de ruff/mypy son refactors sin efecto observable (mismo orden y número de consumos del `rng`, mismas
  operaciones de punto flotante en el mismo orden).
- Convenciones de §1 vigentes: inglés en código, docs, notebook y README; docstrings numpy concisos; pocos comentarios;
  sin `print` en `relaxgen/`.
- Todo lo de esta fase se verifica con comandos locales reproducibles (§31) y en CI (§27). No se publica nada ni se
  activa ningún servicio: los pasos manuales están en §30.
- Prototipos de este contrato: `scratchpad/arch3/` (copia del repo con la config propuesta, mkdocs, notebook y
  workflows; validados con las herramientas del brief).

Propiedad de archivos (nadie edita archivos de otro; nadie salvo el orquestador hace commit/push):

| Agente | Archivos (crear/modificar) |
|---|---|
| Implementación A | `relaxgen/**` (fixes de ruff/mypy, docstrings §24.6, `relaxgen/py.typed`), `pyproject.toml`, `.github/workflows/ci.yml`, `.github/workflows/docs.yml`, `.github/workflows/release.yml`, `.github/dependabot.yml`, `CHANGELOG.md`, `CONTRIBUTING.md` |
| Implementación B | `mkdocs.yml`, `docs/**` **excepto** `docs/DESIGN.md`, `quickstart.ipynb`, `scripts/execute_notebook.py`, `README.md` |
| QA | `tests/**` |
| Arquitecto | `docs/DESIGN.md` |

`.gitignore` no cambia (ya ignora `/site`, `.ipynb_checkpoints`, `.mypy_cache/`, `.ruff_cache/`, `build/`, `dist/`,
`*.egg-info/`).

## 21. Lint: ruff (Implementación A; QA para `tests/`)

### 21.1 Configuración exacta (`pyproject.toml`)

```toml
[tool.ruff]
target-version = "py311"
line-length = 120

[tool.ruff.lint]
select = ["E", "W", "F", "I", "B", "UP", "SIM", "C4", "NPY", "PIE", "RUF", "PERF"]
ignore = ["SIM300", "RUF022", "C408"]

[tool.ruff.lint.per-file-ignores]
"tests/**" = ["NPY002", "PERF401"]
"*.ipynb" = ["E402"]

[tool.ruff.lint.isort]
known-first-party = ["relaxgen", "benchmarks"]
```

Justificación:
- `line-length = 120`: máximo real medido = 111 en `relaxgen/` (1 línea > 110) y 123 en `tests/` (2 líneas > 120).
  120 no obliga a reflujar código y deja solo 2 correcciones en tests.
- `select`: pycodestyle (`E`, `W`), pyflakes (`F`, detecta el `bits` sin asignar de `quantum.py`), isort (`I`),
  bugbear (`B`), pyupgrade a 3.11 (`UP`), simplify (`SIM`), comprehensions (`C4`), reglas numpy (`NPY`: prohíbe el
  `np.random` global, coherente con §1), `PIE`, `RUF`, `PERF`. Se descartan `PT` (53 avisos de estilo de aserción en
  tests sin valor), `N` (los nombres matemáticos `X`, `F`, `V`, `N`, `L` son deliberados), `D` (docstrings ya
  revisados por mkdocs `--strict`), `S`, `PL` y `ANN` (mypy cubre tipos).
- `ignore`: `SIM300` (falso positivo: trata `X < low` como "yoda" porque `X` está en mayúsculas); `RUF022` (el orden
  de `__all__` es intencional y está fijado en §1/§17.2); `C408` (`dict(a=1)` es legible para kwargs de tests).
- Tests: `NPY002` (los tests de semilla tocan `np.random.seed`/`get_state` a propósito para comprobar que la librería
  no usa el estado global), `PERF401` (script de golden). `exec` no necesita excepción (`S` no está seleccionado).
- Notebook: `ruff check .` incluye `quickstart.ipynb`; `E402` se ignora porque la celda de instalación importa tras el
  `pip install`. Ruff exime la última expresión de cada celda de `B018`.
- `known-first-party` incluye `benchmarks` (módulo de `tests/` importado como `from benchmarks import ...`): con esto el
  orden de imports actual de los tests ya es válido (0 avisos `I001`).

### 21.2 Comando y resultado esperado

`ruff check .` desde la raíz (respeta `.gitignore`) → **0 avisos**. Línea base con esta config (prototipo):
12 avisos, todos triviales:

| Archivo | Regla | Corrección | Dueño |
|---|---|---|---|
| `relaxgen/{api,core/base,core/objective,core/tracking,core/validation,utils/curve_fitting,algorithms/genetic,algorithms/symbolic_regression}.py` | `UP035` ×8 | `Callable`, `Sequence` desde `collections.abc` (`ruff check --fix`) | A |
| `relaxgen/algorithms/quantum.py:97` | `F821` | ver §22.3 | A |
| `tests/algorithms/test_ga_operators.py:39`, `tests/core/test_seed.py:71` | `E501` | partir la línea | QA |
| `tests/test_api_phase2.py:2` | `F401` | quitar `Path` (o desaparece al reescribir el test, §28.5) | QA |

Los archivos nuevos (`scripts/execute_notebook.py`, `quickstart.ipynb`, tests nuevos) DEBEN pasar ruff (celdas del
notebook ≤ 120 columnas, sin `;`).

### 21.3 `ruff format`: NO se aplica

Medido con ruff 0.17.7 y `line-length = 120`: reformatearía **34 de 52 archivos** (~700 líneas cambiadas en
`relaxgen/` y ~490 en `tests/`), sobre todo convirtiendo las firmas con sangría colgante en una línea por parámetro y
expandiendo `__all__`. Es ruido en `git blame`, no corrige nada y choca con la consigna de no reformatear todo. Por
tanto: sin `[tool.ruff.format]`, sin `ruff format --check` en CI. El estilo existente (sangría colgante alineada,
≤ 120 columnas) es la convención documentada en `CONTRIBUTING.md`.

## 22. Tipos: mypy y `py.typed` (Implementación A)

### 22.1 Configuración exacta

```toml
[tool.mypy]
python_version = "3.11"
files = ["relaxgen"]
strict = true
warn_return_any = false
warn_unreachable = true
```

Comando: `mypy` (sin argumentos, desde la raíz) → **0 errores** ("Success: no issues found in 22 source files").
Alcance: solo `relaxgen/` (no `tests/`, ni `scripts/`, ni el notebook).

Justificación de `strict` menos `warn_return_any`: todas las funciones ya están anotadas (strict no reporta ningún
`no-untyped-def`); `strict` añade 15 `type-arg` (`Callable` sin parámetros) baratos de corregir y útiles para los
usuarios del `py.typed`. `warn_return_any` reportaría 15 `no-any-return` causados por los stubs de numpy (`np.where`,
`np.clip`, operaciones de arrays devuelven `Any`); corregirlos exigiría `cast`/`float(...)` sin valor y con riesgo de
cambiar tipos devueltos (p.ej. `np.float64` → `float`), así que se desactiva.

numpy: se usan los stubs que trae numpy (sin plugin; `numpy.typing.mypy_plugin` está deprecado). Anotaciones con
`np.ndarray` (o `numpy.typing.NDArray[np.float64]` si A lo prefiere); `ArrayLike` de `numpy.typing` para entradas.
Nota: el resultado de mypy depende de la versión de numpy instalada; CI usa la última para Python 3.13.

### 22.2 Línea base (prototipo, mypy 2.4.1 + numpy 2.5)

38 errores en 7 archivos: 15 `type-arg` (`Callable` → `Callable[..., Any]` o una firma precisa; se recomienda
definir alias en el módulo que ya los tiene, p.ej. `Constraints`, `Callback`), y 23 de inferencia:
`core/objective.py:74-75` y `core/base.py:164` y `core/tracking.py:137-148` (`Optional` sin estrechar),
`algorithms/eda.py:129`, `algorithms/differential_evolution.py:106`, `algorithms/symbolic_regression.py:126,188,206,
309,312,372`, `algorithms/genetic.py:169-171,200-204` (variables reutilizadas con otro tipo: `p` entero del bucle y
luego array de probabilidades; `cuts` 1-D y luego 2-D) y `algorithms/quantum.py:97`.

### 22.3 Reglas para las correcciones

- Permitido: anotar variables, renombrar variables reutilizadas (`p` → `probs`, `cuts` → `cut`/`cuts2`), estrechar
  `Optional` con `assert x is not None` (invariantes internas ya garantizadas) o `typing.cast`, separar ramas
  escalar/array, convertir `list` a `np.ndarray` donde ya se convertía después.
- Prohibido: cambiar firmas públicas o su semántica, cambiar valores por defecto, alterar el orden de operaciones
  numéricas o de consumos del `rng`, añadir `# type: ignore` nuevos salvo que no haya alternativa (y siempre con
  código, p.ej. `# type: ignore[arg-type]`). Los 3 `type: ignore` existentes en `symbolic_regression.py` se
  sustituyen por anotaciones si es posible (con `strict`, `warn_unused_ignores` está activo).
- **`quantum.py`**: `bits` se usa en `k > 0` antes de asignarse en el cuerpo del bucle (funciona porque `k = 0` lo
  asigna). Reestructurar sin cambiar el orden de consumo: observar/decodificar/evaluar/`update`/`record(0)` de la
  población inicial **antes** del bucle y luego `for k in range(1, generations + 1)` con rotación → mutación →
  observar → decodificar → evaluar → `update` → `record(k)`. `test_compat_v1_0.py` verifica la equivalencia bit a bit.
- Docstrings: ver §24.6 (mismo PR, dueño A).

### 22.4 `py.typed`

Archivo vacío `relaxgen/py.typed`, incluido en el wheel y en el sdist mediante
`[tool.setuptools.package-data] relaxgen = ["py.typed"]` (verificado con `python -m build`: aparece en ambos). Se
añade el classifier `Typing :: Typed`.

## 23. `pyproject.toml` final (Implementación A)

Contenido completo y exacto (orden de tablas incluido):

```toml
[build-system]
requires = ["setuptools>=77.0"]
build-backend = "setuptools.build_meta"

[project]
name = "relax-gen"
version = "1.1.0"
description = "Bio-inspired optimization algorithms (GA, quantum GA, DE, EDA, genetic programming) with a simple API"
readme = "README.md"
license = "MIT"
license-files = ["LICENSE"]
authors = [
  { name = "Luis", email = "luisirach54@gmail.com" }
]
requires-python = ">=3.11"
dependencies = ["numpy>=1.24"]
keywords = [
  "optimization", "evolutionary-algorithms", "genetic-algorithm", "differential-evolution",
  "estimation-of-distribution", "quantum-inspired", "genetic-programming", "symbolic-regression",
  "metaheuristics", "curve-fitting",
]
classifiers = [
  "Development Status :: 5 - Production/Stable",
  "Intended Audience :: Science/Research",
  "Intended Audience :: Developers",
  "Intended Audience :: Education",
  "Operating System :: OS Independent",
  "Programming Language :: Python :: 3",
  "Programming Language :: Python :: 3 :: Only",
  "Programming Language :: Python :: 3.11",
  "Programming Language :: Python :: 3.12",
  "Programming Language :: Python :: 3.13",
  "Programming Language :: Python :: 3.14",
  "Topic :: Scientific/Engineering",
  "Topic :: Scientific/Engineering :: Mathematics",
  "Topic :: Scientific/Engineering :: Artificial Intelligence",
  "Typing :: Typed",
]

[project.optional-dependencies]
test = ["pytest>=8", "pyyaml>=6", "setuptools>=77.0"]
docs = ["mkdocs>=1.6,<2", "mkdocs-material>=9.6", "mkdocstrings[python]>=1.0"]
notebook = ["nbclient>=0.10", "nbformat>=5.10", "ipykernel>=6.29", "matplotlib>=3.8"]
dev = ["relax-gen[test,docs,notebook]", "ruff>=0.17,<0.18", "mypy>=2.4,<3", "build>=1.2", "twine>=6.1"]

[project.urls]
Homepage = "https://github.com/LuisPablo54/relax_gen"
Documentation = "https://luispablo54.github.io/relax_gen/"
Repository = "https://github.com/LuisPablo54/relax_gen"
Issues = "https://github.com/LuisPablo54/relax_gen/issues"
Changelog = "https://github.com/LuisPablo54/relax_gen/blob/main/CHANGELOG.md"

[tool.setuptools.packages.find]
include = ["relaxgen*"]

[tool.setuptools.package-data]
relaxgen = ["py.typed"]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = [".", "tests"]
addopts = "-ra --strict-markers"
markers = [
  "slow: slow tests (e.g. building a wheel); deselect with -m 'not slow'",
  "notebook: executes quickstart.ipynb (needs the 'notebook' extra)",
]

# + los bloques [tool.ruff], [tool.ruff.lint], [tool.ruff.lint.per-file-ignores], [tool.ruff.lint.isort] de §21.1
# + el bloque [tool.mypy] de §22.1 (en ese orden, al final del archivo)
```

Notas:
- **Licencia SPDX (PEP 639)**: `license = "MIT"` + `project.license-files`, y se elimina
  `[tool.setuptools] license-files` (setuptools ≥ 77 lo marca deprecado y anuncia que dejará de construir tras
  2027-02-18). Por eso `requires = ["setuptools>=77.0"]` y **no** hay classifier `License :: ...` (setuptools rechaza
  ambos a la vez). Verificado: `python -m build` sin avisos, `twine check --strict` PASSED, `METADATA` con
  `License-Expression: MIT`, los 5 `Project-URL` y `Typing :: Typed`.
- `test` incluye `pyyaml` (tests de `mkdocs.yml` y workflows, §28) y `setuptools>=77` (tests de empaquetado; desde
  Python 3.12 los runners no traen setuptools).
- `docs`: `mkdocs<2` porque MkDocs 2 no es compatible con Material/mkdocstrings. Versiones verificadas: mkdocs 1.6.1,
  mkdocs-material 9.8.2, mkdocstrings 1.0.8, mkdocstrings-python 2.0.11.
- `dev` es autorreferente (resuelve con pip; verificado con `pip install --dry-run ".[dev]"`). Cotas superiores en
  ruff/mypy para que una versión nueva con reglas nuevas no rompa CI sin cambios en el repo.
- `version` y `dependencies` NO cambian (los tests de §8/§18 lo comprueban).

## 24. Sitio de documentación (Implementación B; docstrings: A)

### 24.1 `mkdocs.yml` exacto

```yaml
site_name: RelaxGEN
site_description: Bio-inspired optimization algorithms (GA, quantum GA, DE, EDA, genetic programming) with a simple API
site_url: https://luispablo54.github.io/relax_gen/
repo_url: https://github.com/LuisPablo54/relax_gen
repo_name: LuisPablo54/relax_gen
edit_uri: edit/main/docs/
copyright: Copyright &copy; RelaxGEN contributors &middot; MIT License

exclude_docs: |
  DESIGN.md

theme:
  name: material
  features:
    - navigation.sections
    - navigation.top
    - navigation.footer
    - content.code.copy
    - search.suggest
  palette:
    - media: "(prefers-color-scheme: light)"
      scheme: default
      primary: teal
      toggle:
        icon: material/brightness-7
        name: Switch to dark mode
    - media: "(prefers-color-scheme: dark)"
      scheme: slate
      primary: teal
      toggle:
        icon: material/brightness-4
        name: Switch to light mode

plugins:
  - search
  - mkdocstrings:
      default_handler: python
      handlers:
        python:
          paths: [.]
          options:
            docstring_style: numpy
            docstring_section_style: table
            show_root_heading: true
            show_root_full_path: false
            show_source: false
            show_signature_annotations: true
            separate_signature: true
            merge_init_into_class: true
            members_order: source
            filters: ["!^_"]
            heading_level: 2

markdown_extensions:
  - admonition
  - attr_list
  - md_in_html
  - tables
  - toc:
      permalink: true
  - pymdownx.details
  - pymdownx.highlight:
      anchor_linenums: true
  - pymdownx.inlinehilite
  - pymdownx.superfences
  - pymdownx.snippets:
      base_path: ["."]
      check_paths: true

validation:
  nav:
    omitted_files: warn
    not_found: warn
  links:
    not_found: warn
    anchors: warn
    absolute_links: warn
    unrecognized_links: warn

nav:
  - Home: index.md
  - Installation: installation.md
  - Quickstart: quickstart.md
  - User guide:
      - Choosing an algorithm: guide/choosing-an-algorithm.md
      - Objective functions and vectorization: guide/objective-functions.md
      - Bounds: guide/bounds.md
      - Constraints: guide/constraints.md
      - Integer variables: guide/integer-variables.md
      - Early stopping and callbacks: guide/early-stopping.md
      - Seeds and reproducibility: guide/reproducibility.md
      - Verbose output and logging: guide/logging.md
      - Curve fitting: guide/curve-fitting.md
      - Symbolic regression: guide/symbolic-regression.md
      - Custom operators and strategies: guide/custom-operators.md
  - API reference:
      - Overview: api/index.md
      - Shortcuts: api/shortcuts.md
      - Optimizers: api/optimizers.md
      - Symbolic regression: api/symbolic-regression.md
      - Results and states: api/results.md
      - Curve fitting: api/curve-fitting.md
      - Core utilities: api/core.md
  - Migrating from 0.4: migration.md
  - Changelog: changelog.md
  - Contributing: contributing.md
```

Reglas:
- El archivo DEBE poder leerse con `yaml.safe_load` (QA lo parsea): prohibidos tags `!!python/...` y `!ENV` (por eso
  no se usa `pymdownx.emoji`).
- Sin `inventories` externos (python/numpy): exigirían red en el build y fallan en entornos aislados (verificado).
- `mkdocs build --strict` (con `NO_MKDOCS_2_WARNING=1` para silenciar el banner informativo de Material) → **0
  warnings**. Prototipo con todas las clases públicas renderizadas: 0 warnings sin tocar docstrings; las referencias
  cruzadas inválidas sí producen warning (verificado), por eso §24.6 es obligatorio.
- Se ejecuta desde la raíz del repo (los `paths: [.]` y `base_path` son relativos a ella). No hace falta instalar el
  paquete: griffe lo analiza estáticamente.

### 24.2 `docs/DESIGN.md`: excluido del sitio

Se excluye con `exclude_docs` (no se construye ni se enlaza). Motivos: está en español mientras todo el sitio está en
inglés; es un contrato interno normativo (mensajes exactos, tolerancias de tests, propiedad de archivos entre agentes)
que confundiría a un usuario; y duplicaría o contradiría la guía de usuario. Se enlaza desde `CONTRIBUTING.md` con URL
absoluta de GitHub para contribuidores.

### 24.3 Páginas y contenido mínimo

Todas en inglés. Cada página de `guide/` y `quickstart.md` DEBE contener al menos un bloque ejecutable (§24.5) y
enlazar a su página de API relevante (enlaces relativos `.md` entre páginas, que mkdocs valida).

| Página | Contenido mínimo |
|---|---|
| `index.md` | Qué es RelaxGEN (5 algoritmos, API estilo scipy, solo numpy), badge "Open in Colab" (URL de §25.1), instalación en una línea, ejemplo de 3-5 líneas, tabla de algoritmos (la del README), enlaces a Quickstart, User guide, API reference y al notebook en GitHub. |
| `installation.md` | `pip install relax-gen`; Python 3.11+; mientras 1.1 no esté en PyPI: `pip install "git+https://github.com/LuisPablo54/relax_gen"`; extras `test`, `docs`, `notebook`, `dev` (para qué sirve cada uno); instalación de desarrollo (`pip install -e ".[dev]"`); comprobar con `import relaxgen; relaxgen.__version__`. |
| `quickstart.md` | Versión en prosa del notebook (sin matplotlib): minimizar, maximizar, `OptimizeResult` (campos), usar una clase, comparar métodos, `res.history`; enlace al notebook (GitHub) y badge Colab. |
| `guide/choosing-an-algorithm.md` | Tabla por algoritmo (cuándo usarlo, hiperparámetros clave con defaults de §3/§14/§15, `nfev` por generación); recomendación DE por defecto y para ajuste de curvas; EDA multivariante para variables correlacionadas; GA/QGA para estructura desconocida; `SymbolicRegressor` para descubrir expresiones; ejemplo que compara los 4 `method`. |
| `guide/objective-functions.md` | Contrato de §2.3: `x` 1-D `(d,)`, retorno escalar real, NaN/inf = peor, excepciones se propagan; `vectorized=True` con `X (n, d)` → `(n,)`; `nfev` cuenta individuos; maximizar; funciones con datos extra (closures/`functools.partial`). |
| `guide/bounds.md` | Formato `[(low, high), ...]`, `[(lo, hi)] * d`, bounds por variable, errores de §2.2; manejo de fronteras `boundary="clip"\|"reflect"\|"random"` (DE/EDA) y GA/QGA (codificación binaria siempre dentro). |
| `guide/constraints.md` | `g(x) <= 0`, `h(x) == 0` con `eq_tol`, reglas de Deb, varias restricciones (lista o array `(m,)`), vectorizadas, `res.feasible`, `res.constraint_violation`, `violation_history`, aviso de normalización (§12), ejemplo infactible (`success False`). |
| `guide/integer-variables.md` | `integrality`, redondeo half-to-even dentro de bounds, mixto entero/continuo, con restricciones, errores de §13. |
| `guide/early-stopping.md` | `max_nfev`, `target`, `patience`, `tol`; `res.status`/`res.message`/`res.nit`; callback con `GenerationState` (campos, solo lectura, devolver `True` o `StopIteration`); callback en `SymbolicRegressor` (`RegressionState`). |
| `guide/reproducibility.md` | `seed` int/`Generator`/`None` (§2.4); misma semilla ⇒ mismo resultado; un `Generator` avanza entre llamadas; independencia del `random` global; compatibilidad bit a bit 1.0 → 1.1. |
| `guide/logging.md` | `verbose=True`/`N`, logger `"relaxgen"`, silencio por defecto, `logging.basicConfig(level=logging.INFO)` / handlers propios, qué se registra (§2.6). |
| `guide/curve-fitting.md` | `curve_fit_objective` con modelos `"polynomial"`, `"exponential"`, `"sine"` y callable, métricas; datos generados en el ejemplo (sin `tests/data.csv`); elección de bounds; DE vs EDA multivariante. |
| `guide/symbolic-regression.md` | `fit`/`predict`/`expression_`/`history_`; `function_set` y operadores unarios; multivariable con `feature_names`; `parsimony_coefficient`, `max_depth`; parada temprana; acceso a `best_tree_` y `Node`. |
| `guide/custom-operators.md` | GA: `crossover` (`one_point`, `two_point`, `uniform`), `mutation`, `selection` (incl. callables con sus firmas y validaciones de §14.1); DE: `strategy`; `boundary`; EDA `model="multivariate"`, `covariance_scale`. |
| `api/index.md` | Tabla de objetos públicos (nombre, qué es, enlace autoref) — sin directivas `:::`. |
| `api/*.md` restantes | Solo título H1, una frase y las directivas de §24.4. |
| `migration.md` | Tabla 0.4.x → 1.x (la del README actual / §6), con ejemplos antes/después (bloques 0.4 marcados `<!-- no-run -->`), nota de 1.0 → 1.1 (sin rupturas). |
| `changelog.md` | Exactamente `--8<-- "CHANGELOG.md"` (incluye el archivo de la raíz). |
| `contributing.md` | Exactamente `--8<-- "CONTRIBUTING.md"`. |

Enlaces: entre páginas, relativos a `.md`; a archivos del repo fuera de `docs/` (notebook, `DESIGN.md`, LICENSE),
URL absoluta `https://github.com/LuisPablo54/relax_gen/blob/main/...` (un enlace relativo fuera de `docs_dir`
produce warning en `--strict`). Por la inclusión con snippets, `CHANGELOG.md` y `CONTRIBUTING.md` DEBEN usar solo
URLs absolutas.

### 24.4 Referencia de API (directivas exactas, una por línea separadas por línea en blanco)

| Página | Directivas |
|---|---|
| `api/shortcuts.md` | `::: relaxgen.minimize`, `::: relaxgen.maximize`, `::: relaxgen.api.METHODS` |
| `api/optimizers.md` | `::: relaxgen.BaseOptimizer`, `::: relaxgen.DifferentialEvolution`, `::: relaxgen.EDA`, `::: relaxgen.GeneticAlgorithm`, `::: relaxgen.QuantumGeneticAlgorithm` |
| `api/symbolic-regression.md` | `::: relaxgen.SymbolicRegressor`, `::: relaxgen.algorithms.Node`, `::: relaxgen.algorithms.OPERATORS`, `::: relaxgen.algorithms.UNARY_OPERATORS`, `::: relaxgen.algorithms.protected_div`, `::: relaxgen.algorithms.protected_exp`, `::: relaxgen.algorithms.protected_log`, `::: relaxgen.algorithms.protected_sqrt` |
| `api/results.md` | `::: relaxgen.OptimizeResult`, `::: relaxgen.core.GenerationState`, `::: relaxgen.core.RegressionState` |
| `api/curve-fitting.md` | `::: relaxgen.curve_fit_objective`, `::: relaxgen.utils.polynomial`, `::: relaxgen.utils.exponential`, `::: relaxgen.utils.sine` |
| `api/core.md` | `::: relaxgen.core.normalize_bounds`, `::: relaxgen.core.normalize_integrality`, `::: relaxgen.core.normalize_constraints`, `::: relaxgen.core.apply_boundary`, `::: relaxgen.core.deb_fitness`, `::: relaxgen.core.best_index`, `::: relaxgen.core.better_or_equal`, `::: relaxgen.algorithms.decode_binary`, `::: relaxgen.algorithms.observe` |

(Verificado: los atributos de módulo `METHODS`/`OPERATORS` se renderizan con su valor; las rutas canónicas, p.ej.
`relaxgen.api.minimize`, también resuelven como autorefs.)

### 24.5 Bloques de código ejecutables (B escribe; QA verifica)

- Se ejecuta todo bloque cuya línea de apertura sea exactamente `` ```python `` (columna 0, tres backticks, opcionalmente
  seguido de un espacio y atributos de superfences, p.ej. `` ```python title="x.py" ``) en `docs/**/*.md` (salvo
  `DESIGN.md`) y en `README.md`. Cierre: línea `` ``` `` en columna 0.
- **No se ejecuta** un bloque `python` si la línea inmediatamente anterior a la apertura es exactamente
  `<!-- no-run -->` (comentario HTML invisible en el sitio y en GitHub). Uso: código 0.4.x, pseudo-código, ejemplos
  que fallan a propósito. Otros lenguajes (`bash`, `text`, `toml`, `console`) nunca se ejecutan.
- Prohibido un bloque `python` indentado (p.ej. dentro de una admonición): QA falla si encuentra una apertura
  `` ```python `` con sangría. Los ejemplos van a nivel superior.
- **Namespace compartido por página**: los bloques de un archivo se ejecutan en orden en un único `dict` nuevo por
  archivo (`{"__name__": "__docs__"}`); un bloque puede usar lo definido en los anteriores de la misma página, nunca
  de otra página.
- Requisitos de contenido: solo `numpy` y `relaxgen` (sin matplotlib, sin red, sin leer `tests/`), semillas fijas en
  toda llamada estocástica, tamaños pequeños (cada bloque < 2 s, cada página < 5 s en el entorno de referencia), sin
  escribir archivos. Las salidas esperadas se muestran como comentarios (`# ~[0, 0]`), no como bloques de salida.

### 24.6 Docstrings (Implementación A)

mkdocstrings no interpreta roles de Sphinx (se ven literalmente, p.ej. "Subclasses implement :meth: _optimize").
Sustituir los 11 existentes por autorefs de mkdocstrings (validadas por `--strict`) o por código literal:

| Ubicación | Nuevo texto |
|---|---|
| `api.py:67` `` :meth:`relaxgen.BaseOptimizer.minimize` `` | ``[`BaseOptimizer.minimize`][relaxgen.BaseOptimizer.minimize]`` |
| `api.py:95` `` :func:`minimize` `` | ``[`minimize`][relaxgen.minimize]`` |
| `core/base.py:28` `` :meth:`_optimize` `` | ``` ``_optimize`` ``` (privado, no renderizado) |
| `core/base.py:94`, `core/tracking.py:58` `` :class:`~relaxgen.core.GenerationState` `` / `` :class:`GenerationState` `` | ``[`GenerationState`][relaxgen.core.GenerationState]`` |
| `core/base.py:114` `` :meth:`minimize` `` | ``[`minimize`][relaxgen.BaseOptimizer.minimize]`` |
| `core/state.py:59` `` :class:`~relaxgen.SymbolicRegressor` `` | ``[`SymbolicRegressor`][relaxgen.SymbolicRegressor]`` |
| `differential_evolution.py:40`, `eda.py:49`, `genetic.py:109` `` :class:`~relaxgen.BaseOptimizer` `` | ``[`BaseOptimizer`][relaxgen.BaseOptimizer]`` |

Regla general: ningún `:meth:`, `:func:`, `:class:`, `:attr:`, `:mod:` en `relaxgen/` (QA lo comprueba); las autorefs
apuntan a objetos renderizados en §24.4. Los ejemplos `>>>` existentes (9 doctests, pasan hoy) se mantienen y QA los
ejecuta (§28.3). El `objective` anidado de `curve_fitting.py` (sin docstring) no se renderiza y no requiere cambios.

## 25. Notebook `quickstart.ipynb` (Implementación B)

### 25.1 Requisitos

- Ruta: raíz del repo. **Idioma: inglés** (coherente con README, docs y código). Kernel `python3`
  (`metadata.kernelspec = {"name": "python3", "display_name": "Python 3", "language": "python"}`), nbformat 4,
  `nbformat_minor` ≥ 5 (ids de celda obligatorios).
- `metadata.language_info` = exactamente `{"name": "python", "pygments_lexer": "ipython3"}` (sin `version`).
  Sin metadatos volátiles: ninguna celda con `metadata.execution` (timestamps), sin `widgets`, sin rutas locales
  (`/home/`, `/tmp/`, `/Users/`, `C:\\`) en todo el JSON. Ids de celda en kebab-case, únicos y estables (los de código,
  fijos en §25.2).
- Guardado **con salidas**: cada celda de código con `execution_count` = 1, 2, … consecutivos y al menos una salida;
  ninguna salida `error` ni stream `stderr`; al menos una salida `image/png` (gráfica de convergencia). Tamaño del
  archivo < 300 KB.
- Semillas fijas en todo lo estocástico (incluidos los datos generados con `np.random.default_rng(0)`). Ejecución
  completa < 60 s (prototipo: ~3 s). No depende de `tests/` ni de archivos de datos.
- Primera celda (markdown) con el badge exacto:
  `[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LuisPablo54/relax_gen/blob/main/quickstart.ipynb)`
  y enlace a la documentación `https://luispablo54.github.io/relax_gen/`.
- Funciona (a) clonado el repo, ejecutándolo desde la raíz sin instalar nada (el kernel arranca con cwd = raíz y
  `relaxgen/` es importable), y (b) en Colab, donde la celda `setup` instala el paquete.

### 25.2 Esquema celda a celda

Celdas de código con id fijo, en este orden (QA comprueba la secuencia exacta de ids de código); entre ellas, celdas
markdown breves (1-4 frases, id libre en kebab-case) que explican cada paso para un primerizo:

| # | id (código) | Contenido | Salida esperada |
|---|---|---|---|
| 0 | — (markdown `intro`) | Título "RelaxGEN quickstart", badge Colab, qué es, lista de lo que se verá, enlace a docs | — |
| 1 | `setup` | Código exacto de §25.3 | `RelaxGEN 1.1.0` |
| 2 | `minimize` | `from relaxgen import minimize`; esfera 3D en `[(-5, 5)] * 3`, `seed=0`; `print(res.x, res.fun)` (3 líneas efectivas) | vector ~0 y valor ~0 |
| 3 | `result` | `res` (repr de `OptimizeResult`); la celda markdown previa explica `x`, `fun`, `nfev`, `nit`, `history`, `success` | repr multilínea |
| 4 | `maximize` | `maximize` de una función con máximo conocido (p.ej. `-(x0-1)^2-(x1+2)^2`) | `x ≈ [1, -2]` |
| 5 | `compare` | Ackley 2D con los 4 `method` (`"de"`, `"eda"`, `"ga"`, `"qga"`), misma semilla y tamaños; `results = {...}`; imprime tabla `method / fun / nfev` | 4 líneas |
| 6 | `convergence-plot` | matplotlib: `semilogy` de `res.history` de cada método de `results`, etiquetas y leyenda, `plt.show()` | `image/png` |
| 7 | `vectorized` | Función vectorizada `X (n, d) -> (n,)` con `vectorized=True`; misma semilla que la versión por individuo y `np.allclose` de ambos `x` | `True` y valores |
| 8 | `constraints` | `min x0²+x1²` s.a. `x0 + x1 >= 1` (`constraints=lambda x: 1 - x[0] - x[1]`) | `x ≈ [0.5, 0.5]`, `feasible True` |
| 9 | `integers` | `integrality=[True, True, False]` (ejemplo de §13/README) | `[3., -1., ~0.3]` |
| 10 | `early-stopping` | `target`/`patience` con `generations` grande; muestra `res.status`, `res.nit`, `res.message`; y un callback que para cuando `state.fun < 1e-3` | estados `"target"`/`"callback"` |
| 11 | `curve-fitting` | Datos generados en el notebook (`rng = np.random.default_rng(0)`, p.ej. `y = 2.5·exp(-0.8x) + ruido`); `curve_fit_objective("exponential", x, y)`; `minimize`; imprime parámetros; gráfica datos + ajuste | parámetros ≈ `[2.5, -0.8]` (+ `image/png`) |
| 12 | `symbolic-regression` | `SymbolicRegressor(population_size=200, generations=30, max_depth=4, seed=0)` sobre `x² + 2x + 1`; `expression_` y MSE | expresión |
| 13 | — (markdown `next-steps`) | Enlaces: guía de usuario, API, guías concretas (restricciones, operadores), changelog, issues | — |

### 25.3 Celda `setup` (código exacto)

```python
import importlib
import subprocess
import sys


def relaxgen_available(min_version=(1, 1)):
    try:
        import relaxgen
    except ImportError:
        return False
    return tuple(int(part) for part in relaxgen.__version__.split(".")[:2]) >= min_version


if not relaxgen_available():
    # Colab or a fresh environment: install RelaxGEN 1.1+ from PyPI, or from GitHub as a fallback.
    for spec in ("relax-gen>=1.1", "git+https://github.com/LuisPablo54/relax_gen"):
        if subprocess.run([sys.executable, "-m", "pip", "install", "-q", spec], check=False).returncode == 0:
            break
    for name in [m for m in sys.modules if m == "relaxgen" or m.startswith("relaxgen.")]:
        del sys.modules[name]
    importlib.invalidate_caches()

import numpy as np

import relaxgen

print("RelaxGEN", relaxgen.__version__)
```

Desde la raíz del clon, `import relaxgen` encuentra el paquete local y no se instala nada (QA lo verifica con la salida
`RelaxGEN 1.1.0`). En Colab, mientras 1.1 no esté en PyPI, el primer `pip install` falla y se instala desde GitHub
(`main`); tras la publicación (§30) se instala desde PyPI sin cambiar el notebook.

### 25.4 Regeneración de salidas

Comando exacto (desde la raíz, con el extra `notebook` instalado): `python scripts/execute_notebook.py`.
`scripts/execute_notebook.py` (B, debe pasar ruff) hace exactamente esto:

```python
"""Execute quickstart.ipynb in place with clean, reproducible metadata."""

import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent


def main(path: Path = ROOT / "quickstart.ipynb") -> None:
    nb = nbformat.read(path, as_version=4)
    NotebookClient(nb, timeout=120, kernel_name="python3", record_timing=False,
                   resources={"metadata": {"path": str(ROOT)}}).execute()
    nb.metadata["language_info"] = {"name": "python", "pygments_lexer": "ipython3"}
    nb.metadata.pop("widgets", None)
    nbformat.validate(nb)
    nbformat.write(nb, path)


if __name__ == "__main__":
    main(*(Path(arg) for arg in sys.argv[1:]))
```

Verificado en el prototipo: dos ejecuciones seguidas producen un archivo **idéntico byte a byte** (PNG incluido) y sin
metadatos volátiles. `jupyter execute --inplace` NO se usa (añade timestamps por celda y `language_info.version`).
El notebook se crea/edita con cualquier herramienta, pero el archivo versionado DEBE ser la salida de este script.

## 26. README, CHANGELOG y CONTRIBUTING

### 26.1 `README.md` (Implementación B)

Es también la descripción larga en PyPI: **todos los enlaces a archivos del repo con URL absoluta**
(`https://github.com/LuisPablo54/relax_gen/blob/main/...`); solo se permiten anclas `#...` como enlaces relativos.
Estructura final (en este orden):

1. `# 🧬 RelaxGEN: Bio-inspired Optimization Library` (título actual).
2. Badges, en una línea y con estas URLs exactas:
   - `[![CI](https://github.com/LuisPablo54/relax_gen/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/LuisPablo54/relax_gen/actions/workflows/ci.yml)`
   - `[![Docs](https://github.com/LuisPablo54/relax_gen/actions/workflows/docs.yml/badge.svg?branch=main)](https://luispablo54.github.io/relax_gen/)`
   - `[![PyPI Version](https://img.shields.io/pypi/v/relax-gen?color=blue)](https://pypi.org/project/relax-gen/)`
   - `[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)`
   - `[![License](https://img.shields.io/github/license/LuisPablo54/relax_gen)](https://github.com/LuisPablo54/relax_gen/blob/main/LICENSE)`
   - `[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LuisPablo54/relax_gen/blob/main/quickstart.ipynb)`
3. `## 💡 What is RelaxGEN?` (párrafo + viñetas actuales).
4. `## 🚀 Installation`: `pip install relax-gen` (bloque `bash`), "Python 3.11+", y nota: hasta que 1.1.0 esté en
   PyPI, `pip install "git+https://github.com/LuisPablo54/relax_gen"`.
5. `## Quick Start`: el ejemplo Ackley con `minimize` y el de `GeneticAlgorithm` actuales (ejecutables, §24.5) + una
   frase sobre `maximize`/`vectorized` + "Try it in your browser" con enlace al notebook en GitHub y en Colab.
6. `## Algorithms`: tabla actual.
7. `## What's new in 1.1`: lista de viñetas SIN código (early stopping/callbacks, restricciones, enteros, operadores
   GA/estrategias DE/`boundary`, EDA multivariante, GP multivariable y unarios, `py.typed`), cada una enlazando a su
   guía en el sitio (`https://luispablo54.github.io/relax_gen/guide/<página>/`), y la frase de compatibilidad bit a
   bit con 1.0.
8. `## 📚 Documentation`: enlaces al sitio (User guide, API reference, Migrating from 0.4, Changelog).
9. `## Migrating from 0.4.x`: una frase ("1.0 is a breaking release...") + enlace a la página de migración (la tabla
   se mueve a `docs/migration.md`).
10. `## 🤝 Contributing`: 2-3 frases + enlace absoluto a `CONTRIBUTING.md`.
11. `## 📄 License` (actual).

Se mueven a las docs: "Curve fitting", "Symbolic regression", todos los ejemplos de "What's new in 1.1" (a las guías
correspondientes) y la tabla de migración. Se elimina el enlace a la Wiki (la documentación es el sitio). El README
DEBE seguir conteniendo `3.11+` y no contener `alg_stn_bin` (tests de §8).

### 26.2 `CHANGELOG.md` (Implementación A)

Formato Keep a Changelog 1.1.0 + SemVer, en inglés, solo URLs absolutas (se incluye en el sitio). Estructura exacta de
encabezados:

```markdown
# Changelog

All notable changes to this project are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.1.0] - 2026-12-14
### Added
### Changed
### Fixed

## [1.0.0] - 2026-12-13
### Added
### Changed
### Removed
### Fixed

## [0.4.1] - 2026-01-25
### Changed
### Known issues

[Unreleased]: https://github.com/LuisPablo54/relax_gen/compare/v1.1.0...HEAD
[1.1.0]: https://github.com/LuisPablo54/relax_gen/releases/tag/v1.1.0
[1.0.0]: https://github.com/LuisPablo54/relax_gen/pull/1
[0.4.1]: https://pypi.org/project/relax-gen/0.4.1/
```

Contenido (resumido de README, git log y este documento):
- **1.1.0** — Added: restricciones de desigualdad/igualdad con reglas de Deb (`constraints`, `eq_constraints`,
  `eq_tol`); variables enteras (`integrality`); parada temprana (`max_nfev`, `target`, `patience`, `tol`) y callbacks
  (`GenerationState`, `RegressionState`); campos `status`, `constraint_violation`, `feasible`, `violation_history`
  en `OptimizeResult`; operadores GA (`crossover` `two_point`/`uniform`, `selection`/`crossover`/`mutation`
  callables); estrategias DE (`best/1/bin`, `current-to-best/1/bin`, `rand/2/bin`); `boundary`
  (`clip`/`reflect`/`random`) en DE y EDA; EDA multivariante (`model`, `covariance_scale`); GP multivariable,
  `function_set`, operadores unarios, `feature_names`, `n_generations_`, `stop_reason_`; marcador `py.typed`;
  sitio de documentación, notebook `quickstart.ipynb`, CI. Changed: `nit` = generaciones completadas (igual a
  `generations` salvo parada temprana); metadatos del paquete (licencia SPDX, classifiers, URLs). Fixed: robustez del
  bucle de QGA (sin cambio de resultados). Nota: con los defaults, resultados idénticos bit a bit a 1.0.
- **1.0.0** (no publicada en PyPI; se publica directamente 1.1.0) — reescritura incompatible: API unificada
  (`minimize`/`maximize`, una clase por algoritmo, `OptimizeResult`), semillas reproducibles, silencio por defecto con
  logger `"relaxgen"`, `vectorized=True`; Removed: `GEN`, `RelaxGEN`, paquete `relax_gen`, `alg_*`; Changed: nombres
  de parámetros (tabla de §6, enlazar a la página de migración); Fixed: los bugs de §8 (wheel sin subpaquetes, GP que
  no evolucionaba, `fun` de EDA inconsistente con `x`, QGA que maximizaba al minimizar, ruleta, crossover que cambiaba
  el tamaño de población, etc.).
- **0.4.1** — reorganización de paquete e imports (`relaxgen.algorithms...`), DE y GP (0.4.0); Known issues: el wheel
  publicado no incluye los subpaquetes (`import relaxgen` falla); usar 1.1.0. Versiones anteriores: historial de git.

### 26.3 `CONTRIBUTING.md` (Implementación A)

En inglés, solo URLs absolutas. Secciones y comandos exactos:
1. **Development setup**: `git clone`, `python -m venv .venv`, activar, `python -m pip install -e ".[dev]"`.
2. **Running tests**: `pytest`; `pytest -m "not slow"`; `pytest -m notebook` (necesita el extra `notebook`; con
   `RELAXGEN_REQUIRE_NOTEBOOK=1` falla en vez de saltarse si falta).
3. **Lint and types**: `ruff check .` (`ruff check --fix .` para autocorregir); `mypy`. Nota: no se usa
   `ruff format`.
4. **Documentation**: `mkdocs serve`; `mkdocs build --strict`; reglas de bloques (§24.5 resumidas: se ejecutan los
   `python`, `<!-- no-run -->` para excluir, namespace por página).
5. **Quickstart notebook**: editar y regenerar con `python scripts/execute_notebook.py`; debe correr en < 60 s.
6. **Workflows**: validar con `python -m pip install actionlint-py` y `actionlint`.
7. **Conventions**: inglés; docstrings numpy; hiperparámetros keyword-only; aleatoriedad solo vía el `Generator`
   recibido; sin `print` en la librería; pocos comentarios; ≤ 120 columnas; compatibilidad de resultados (los
   golden de `tests/data/golden_v1_0.json` no se regeneran sin decisión explícita); enlace a `docs/DESIGN.md` (URL
   absoluta) como especificación interna (en español).
8. **Pull requests**: fork + rama, commits estilo Conventional Commits (`feat:`, `fix:`, `docs:`, `test:`,
   `refactor:`, `chore:`), tests/ruff/mypy/docs en verde, entrada en `## [Unreleased]` del CHANGELOG, CI verde.
9. **Releasing (maintainers)**: pasos de §30 (configuración única + publicación de cada versión: subir `version` en
   `pyproject.toml` y `relaxgen/__init__.py`, mover `Unreleased` a la versión con fecha, release `vX.Y.Z`).

## 27. CI: GitHub Actions (Implementación A)

Actions fijadas a la major (`@vN`; `pypa/gh-action-pypi-publish@release/v1`, ref recomendada por PyPA). Majors
elegidas (existentes y sobre Node 20/24): `actions/checkout@v5`, `actions/setup-python@v6`,
`actions/upload-artifact@v4`, `actions/download-artifact@v4`, `actions/configure-pages@v5`,
`actions/upload-pages-artifact@v4`, `actions/deploy-pages@v4`. Caché: `setup-python` con `cache: pip` y
`cache-dependency-path: pyproject.toml`. Los tres archivos siguientes son el contenido exacto (validados con
actionlint 1.7.12: 0 errores).

### 27.1 `.github/workflows/ci.yml`

```yaml
name: CI

on:
  push:
    branches: [main]
  pull_request:
  workflow_dispatch:

permissions:
  contents: read

concurrency:
  group: ${{ github.workflow }}-${{ github.ref }}
  cancel-in-progress: true

env:
  PIP_DISABLE_PIP_VERSION_CHECK: "1"
  NO_MKDOCS_2_WARNING: "1"

jobs:
  lint:
    name: Lint (ruff)
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v5
      - uses: actions/setup-python@v6
        with:
          python-version: "3.13"
          cache: pip
          cache-dependency-path: pyproject.toml
      - run: python -m pip install ".[dev]"
      - run: ruff check .

  typecheck:
    name: Type check (mypy)
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v5
      - uses: actions/setup-python@v6
        with:
          python-version: "3.13"
          cache: pip
          cache-dependency-path: pyproject.toml
      - run: python -m pip install ".[dev]"
      - run: mypy

  tests:
    name: Tests (${{ matrix.os }}, Python ${{ matrix.python-version }})
    runs-on: ${{ matrix.os }}
    strategy:
      fail-fast: false
      matrix:
        os: [ubuntu-latest]
        python-version: ["3.11", "3.12", "3.13", "3.14"]
        include:
          - os: windows-latest
            python-version: "3.13"
          - os: macos-latest
            python-version: "3.13"
    steps:
      - uses: actions/checkout@v5
      - uses: actions/setup-python@v6
        with:
          python-version: ${{ matrix.python-version }}
          cache: pip
          cache-dependency-path: pyproject.toml
      - run: python -m pip install ".[test]"
      - run: python -m pytest -m "not notebook"

  notebook:
    name: Quickstart notebook
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v5
      - uses: actions/setup-python@v6
        with:
          python-version: "3.13"
          cache: pip
          cache-dependency-path: pyproject.toml
      - run: python -m pip install ".[test,notebook]"
      - run: python -m pytest -m notebook
        env:
          RELAXGEN_REQUIRE_NOTEBOOK: "1"

  docs:
    name: Docs (mkdocs --strict)
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v5
      - uses: actions/setup-python@v6
        with:
          python-version: "3.13"
          cache: pip
          cache-dependency-path: pyproject.toml
      - run: python -m pip install ".[docs]"
      - run: mkdocs build --strict

  build:
    name: Build and check distribution
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v5
      - uses: actions/setup-python@v6
        with:
          python-version: "3.13"
      - run: python -m pip install build twine
      - run: python -m build
      - run: python -m twine check --strict dist/*
      - name: Install the wheel in a clean venv and run a smoke test
        shell: bash
        run: |
          python -m venv "$RUNNER_TEMP/venv"
          "$RUNNER_TEMP/venv/bin/python" -m pip install dist/*.whl
          cd "$RUNNER_TEMP"
          "$RUNNER_TEMP/venv/bin/python" - <<'PY'
          import importlib.resources
          import relaxgen
          from relaxgen import minimize

          assert relaxgen.__version__ == "1.1.0", relaxgen.__version__
          assert "site-packages" in relaxgen.__file__, relaxgen.__file__
          assert importlib.resources.files("relaxgen").joinpath("py.typed").is_file()
          res = minimize(lambda x: float((x**2).sum()), [(-5, 5)] * 2, seed=0, population_size=10, generations=20)
          assert res.success and res.fun < 1.0, res
          print("smoke test OK:", relaxgen.__version__, res.fun)
          PY
      - uses: actions/upload-artifact@v4
        with:
          name: dist
          path: dist/
```

Notas: los tests corren sobre el árbol fuente (`pythonpath = ["."]`); instalar `.[test]` solo aporta dependencias.
El smoke test corre fuera del repo (`cd "$RUNNER_TEMP"`) para importar el wheel instalado; la versión `"1.1.0"`
está escrita literalmente y se actualiza en cada release (paso incluido en la sección "Releasing" de
`CONTRIBUTING.md`, §26.3).

### 27.2 `.github/workflows/docs.yml`

```yaml
name: Docs

on:
  push:
    branches: [main]
  workflow_dispatch:

permissions:
  contents: read
  pages: write
  id-token: write

concurrency:
  group: pages
  cancel-in-progress: false

jobs:
  build:
    runs-on: ubuntu-latest
    env:
      NO_MKDOCS_2_WARNING: "1"
    steps:
      - uses: actions/checkout@v5
      - uses: actions/setup-python@v6
        with:
          python-version: "3.13"
          cache: pip
          cache-dependency-path: pyproject.toml
      - run: python -m pip install ".[docs]"
      - run: mkdocs build --strict
      - uses: actions/configure-pages@v5
      - uses: actions/upload-pages-artifact@v4
        with:
          path: site

  deploy:
    needs: build
    runs-on: ubuntu-latest
    environment:
      name: github-pages
      url: ${{ steps.deployment.outputs.page_url }}
    steps:
      - id: deployment
        uses: actions/deploy-pages@v4
```

### 27.3 `.github/workflows/release.yml` (trusted publishing)

```yaml
name: Release

on:
  release:
    types: [published]

permissions:
  contents: read

jobs:
  build:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v5
      - uses: actions/setup-python@v6
        with:
          python-version: "3.13"
      - run: python -m pip install build twine
      - run: python -m build
      - run: python -m twine check --strict dist/*
      - name: Check that the tag matches the package version
        shell: bash
        run: |
          version=$(python -c "import tomllib; print(tomllib.load(open('pyproject.toml', 'rb'))['project']['version'])")
          test "${GITHUB_REF_NAME}" = "v${version}"
      - uses: actions/upload-artifact@v4
        with:
          name: dist
          path: dist/

  publish:
    needs: build
    runs-on: ubuntu-latest
    environment:
      name: pypi
      url: https://pypi.org/project/relax-gen/
    permissions:
      id-token: write
    steps:
      - uses: actions/download-artifact@v4
        with:
          name: dist
          path: dist/
      - uses: pypa/gh-action-pypi-publish@release/v1
```

Sin tokens ni `password:` (OIDC). El job `publish` es el único con `id-token: write`.

### 27.4 `.github/dependabot.yml`

```yaml
version: 2
updates:
  - package-ecosystem: github-actions
    directory: /
    schedule:
      interval: monthly
```

(Solo actions: mantiene las majors al día; no se vigilan dependencias de pip para no generar ruido con las cotas
inferiores.)

### 27.5 Validación local de workflows

`actionlint` es instalable desde PyPI (`python -m pip install actionlint-py`; descarga el binario 1.7.12). Comando:
`actionlint` desde la raíz del repo (detecta `.github/workflows/`), o `actionlint .github/workflows/*.yml` fuera de un
checkout git. Resultado esperado: sin salida, código 0. Hay un binario ya instalado en
`scratchpad/arch3/al/bin/actionlint`. (shellcheck no está disponible aquí; actionlint omite ese chequeo.)

## 28. Contrato para QA (Fase 3)

Todos los archivos nuevos pasan ruff (§21). Sin `__init__.py` en `tests/`. Nada de red. `encoding="utf-8"` en toda
lectura de texto (Windows). Las dependencias opcionales se importan con `pytest.importorskip`.

### 28.1 Archivos nuevos

| Archivo | Qué verifica |
|---|---|
| `tests/test_notebook.py` | §28.2 |
| `tests/test_docs_snippets.py` | §24.5 sobre `docs/**/*.md` y `README.md` |
| `tests/test_docs_site.py` | `mkdocs.yml` y páginas (§24) |
| `tests/test_doctests.py` | los ejemplos `>>>` de `relaxgen/` |
| `tests/test_project_files.py` | CHANGELOG, CONTRIBUTING, README, workflows, `py.typed`, docstrings sin roles Sphinx |

### 28.2 Notebook (`tests/test_notebook.py`)

- `test_notebook_is_clean_and_saved_with_outputs` (sin marker; solo `json`): todo lo de §25.1 que es estático
  (kernelspec, `language_info` exacto, nbformat, ids únicos kebab-case, secuencia exacta de ids de código de §25.2,
  `execution_count` 1..n, cada celda de código con salidas, sin `error`/`stderr`, ≥ 1 `image/png`, sin
  `metadata.execution`, sin rutas locales, tamaño < 300 KB, badge y URL de docs en la primera celda, ninguna celda
  referencia `tests/`, `benchmarks` ni `data.csv`, la salida guardada de `setup` empieza por `RelaxGEN 1.1.0`).
- `test_notebook_executes` con `@pytest.mark.notebook`: si `os.environ.get("RELAXGEN_REQUIRE_NOTEBOOK") == "1"`, importa
  `nbclient`, `nbformat`, `ipykernel` y `matplotlib` directamente (fallo si faltan); si no, `pytest.importorskip` de
  cada uno. Ejecuta una copia en memoria con
  `NotebookClient(nb, timeout=120, kernel_name="python3", resources={"metadata": {"path": str(repo_root)}}).execute()`
  (sin escribir el archivo), mide el tiempo total (`< 60 s`), comprueba que no hay salidas `error` y que la salida de
  `setup` contiene `RelaxGEN 1.1.0` (se usó el paquete local; no hubo instalación). No compara las salidas numéricas
  con las guardadas (dependen de la versión de numpy/plataforma).

### 28.3 Docs, doctests y sitio

- `test_docs_snippets.py`: parametrizado por archivo (id = ruta relativa), aplica exactamente §24.5. Ejecución con
  `exec(compile(block, f"{path}:{line}", "exec"), namespace)`, `monkeypatch.chdir(tmp_path)`, salida capturada con
  `capsys`. Guarda y restaura alrededor de cada archivo: handlers, nivel y `propagate` del logger `"relaxgen"` y
  handlers y nivel del root logger (las páginas de logging usan `verbose=True`/`basicConfig`). Tests adicionales:
  ningún `` ```python `` indentado; cada página de `docs/guide/` y `docs/quickstart.md` tiene ≥ 1 bloque ejecutable;
  `README.md` tiene ≥ 2.
- `test_doctests.py`: `doctest.testmod(mod, optionflags=doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE)` para cada
  módulo de `relaxgen` (descubiertos con `pkgutil.walk_packages`); `failed == 0` y ≥ 9 ejemplos en total.
- `test_docs_site.py` (`pytest.importorskip("yaml")`): `yaml.safe_load(mkdocs.yml)`; el `nav` aplanado coincide
  exactamente con la lista de §24.1 y cada archivo existe en `docs/`; todo `docs/**/*.md` salvo `DESIGN.md` está en el
  `nav`; `exclude_docs` contiene `DESIGN.md`; `site_url == "https://luispablo54.github.io/relax_gen/"`; el handler
  python tiene `docstring_style: numpy`; `changelog.md`/`contributing.md` contienen la directiva `--8<--` del archivo
  de la raíz; cada directiva `:::` de `docs/api/*.md` es importable (`importlib` + `getattr`) y el conjunto coincide
  con §24.4. (El build `--strict` lo verifica el job `docs` de CI, no pytest.)

### 28.4 Proyecto, empaquetado y metadatos

- `test_project_files.py`:
  - `CHANGELOG.md`: encabezados `## [Unreleased]`, `## [1.1.0] - ` + fecha ISO, `## [1.0.0] - 2026-12-13`,
    `## [0.4.1] - 2026-01-25`, enlace a keepachangelog; sin enlaces markdown relativos.
  - `CONTRIBUTING.md`: contiene `pip install -e ".[dev]"`, `pytest`, `ruff check .`, `mypy`, `mkdocs build --strict`,
    `python scripts/execute_notebook.py`, `actionlint`, "trusted publish" (case-insensitive) y "GitHub Pages"; sin
    enlaces relativos.
  - `README.md`: las 6 líneas de badge de §26.1 (subcadenas exactas), URL del sitio, `quickstart.ipynb`, `3.11+`;
    todo enlace markdown es absoluto (`http(s)://`) o ancla `#`.
  - Workflows (`yaml.safe_load`; ojo: la clave `on` se lee como `True` en YAML 1.1 → usar `wf.get("on", wf.get(True))`):
    `ci.yml` con jobs exactamente `{lint, typecheck, tests, notebook, docs, build}`, matriz con 3.11–3.14 en
    `ubuntu-latest` + `windows-latest`/`macos-latest` en 3.13, `RELAXGEN_REQUIRE_NOTEBOOK: "1"` en `notebook`;
    `docs.yml` en push a `main` con `pages: write` e `id-token: write`; `release.yml` en `release: published`, job
    `publish` con `environment.name == "pypi"`, `permissions == {"id-token": "write"}`, usa
    `pypa/gh-action-pypi-publish@release/v1` sin `with.password`; todo `uses:` coincide con `@v\d+$` salvo ese.
  - `relaxgen/py.typed` existe; ningún archivo de `relaxgen/` contiene `:meth:`, `:func:`, `:class:`, `:attr:`, `:mod:`.
- `tests/test_packaging.py` (ampliar): `project.urls` con exactamente las claves `Homepage`, `Documentation`,
  `Repository`, `Issues`, `Changelog` y `Documentation == "https://luispablo54.github.io/relax_gen/"`; `license ==
  "MIT"`; ningún classifier `License ::`; classifiers incluyen `3.11`…`3.14` y `Typing :: Typed`; `keywords` no vacío;
  extras `test`, `docs`, `notebook`, `dev` presentes (`pytest` en test, `mkdocstrings` en docs, `nbclient` e `ipykernel`
  en notebook, `ruff` y `mypy` en dev); `package-data` contiene `py.typed`; `build-system.requires ==
  ["setuptools>=77.0"]`; markers `slow` y `notebook` registrados; `tool.ruff.line-length == 120`;
  `tool.mypy.strict is True`.
- `tests/test_regressions.py`: `test_build_py_includes_all_subpackages` y `test_wheel_contains_all_subpackages` pasan a
  `pytest.importorskip("setuptools", minversion="77")` (con setuptools < 77, como el 68 del sistema aquí, no se puede
  leer `license = "MIT"`) y además comprueban `relaxgen/py.typed` en la salida de `build_py` y en el wheel.

### 28.5 Tests existentes que cambian (inevitables; ninguno más)

1. `tests/test_api_phase2.py::test_readme_whats_new_examples_run` y `_readme_new_section_blocks`: se eliminan (la
   sección ya no tiene código, §26.1); la ejecución del README la cubre `test_docs_snippets.py`. Quitar imports sin uso.
2. `tests/test_regressions.py`: los dos tests de build (arriba).
3. `tests/conftest.py`: se elimina `pytest_configure` (el marker `slow` se registra en `pyproject.toml`; con
   `--strict-markers` cualquier marker nuevo DEBE registrarse allí — solo existen `slow` y `notebook`).
4. Correcciones de ruff de §21.2 (`E501` ×2, `F401`).

### 28.6 Presupuesto y markers

- `pytest -m "not notebook"` (job `tests`): < 60 s en total; `test_docs_snippets.py` < 20 s; cada test < 5 s.
- `pytest -m notebook`: < 90 s incluido el arranque del kernel (ejecución del notebook < 60 s).
- Markers: `slow` (existente) y `notebook`. QA usa exactamente esos nombres; Implementación A los registra.

## 29. Interfaces entre agentes

| Interfaz | Valor exacto | Productor → consumidor |
|---|---|---|
| Marker del notebook | `notebook` (registrado en `pyproject.toml`) | A → QA, CI |
| Variable que hace obligatorio el test del notebook | `RELAXGEN_REQUIRE_NOTEBOOK=1` | A (ci.yml) → QA |
| Comando CI notebook | `python -m pytest -m notebook` | A ↔ QA |
| Comando CI tests | `python -m pytest -m "not notebook"` | A ↔ QA |
| Comando lint / tipos / docs | `ruff check .` · `mypy` · `mkdocs build --strict` | A, B, QA |
| Ruta del notebook | `quickstart.ipynb` (raíz) | B → QA, README, docs |
| Ids de celdas de código | `setup, minimize, result, maximize, compare, convergence-plot, vectorized, constraints, integers, early-stopping, curve-fitting, symbolic-regression` | B → QA |
| Salida de `setup` | línea que empieza por `RelaxGEN 1.1.0` | B → QA |
| Regeneración del notebook | `python scripts/execute_notebook.py` | B → A (CONTRIBUTING) |
| Marca de bloque no ejecutable | `<!-- no-run -->` en la línea anterior al `` ```python `` | B → QA |
| `nav` y directivas `:::` | §24.1 y §24.4 | B → QA |
| URL de docs | `https://luispablo54.github.io/relax_gen/` | todos |
| URL Colab | `https://colab.research.google.com/github/LuisPablo54/relax_gen/blob/main/quickstart.ipynb` | B (README, notebook, docs) → QA |
| Badges README | §26.1 | B → QA |
| Encabezados CHANGELOG / comandos CONTRIBUTING | §26.2 / §26.3 | A → QA |
| Workflows | §27 (nombres de archivo y de jobs) | A → QA, README (badges) |
| `py.typed` | `relaxgen/py.typed` + `package-data` | A → QA, CI smoke |
| Extras | `test`, `docs`, `notebook`, `dev` (§23) | A → CI, CONTRIBUTING, docs |

Mientras los otros agentes no hayan terminado, cada uno trabaja contra este contrato (p.ej. QA puede escribir
`test_notebook.py` antes de que exista el notebook; el orquestador integra y ejecuta §31).

## 30. Pasos manuales del usuario (documentar en el PR y en `CONTRIBUTING.md`)

Configuración única:
1. **PyPI, trusted publisher**: en https://pypi.org/manage/project/relax-gen/settings/publishing/ (el proyecto ya
   existe por la 0.4.1) → "Add a new publisher" → GitHub: Owner `LuisPablo54`, Repository `relax_gen`, Workflow
   name `release.yml`, Environment name `pypi`.
2. **GitHub environment**: Settings → Environments → New environment `pypi` (opcional: required reviewers y
   restringir a tags `v*`).
3. **GitHub Pages**: Settings → Pages → Build and deployment → Source: **GitHub Actions**. El siguiente push a `main`
   (o "Run workflow" de `Docs`) publica `https://luispablo54.github.io/relax_gen/`.
4. Opcional: Settings → General → "About" → Website = URL de las docs; desactivar la Wiki o enlazarla al sitio.

Publicación de 1.1.0 (tras fusionar el PR con CI en verde):
5. Releases → "Draft a new release" → tag nuevo `v1.1.0` sobre `main`, título `RelaxGEN 1.1.0`, notas = sección 1.1.0
   del CHANGELOG → "Publish release". `release.yml` construye, comprueba `tag == v{version}` y publica en PyPI.
6. Verificar `pip install relax-gen==1.1.0` en un entorno limpio y el notebook en Colab (ahora instala desde PyPI).
   Si la fecha real difiere de la del CHANGELOG, corregirla en un commit posterior.

## 31. Verificación final (orquestador)

Con `V=/tmp/claude-0/s/429404207461/scratchpad/venv-check/.venv/bin` (añadir antes
`$V/pip install "pytest>=8" "pyyaml>=6" "setuptools>=77"`; nunca `pip install -e` del repo), desde la raíz:

```bash
$V/ruff check .                                   # 0 avisos
$V/mypy                                           # Success: no issues found
RELAXGEN_REQUIRE_NOTEBOOK=1 PYTHONPATH=. $V/python -m pytest      # todo verde (incluye notebook)
python3 -m pytest -m "not notebook"               # intérprete del sistema: verde (build tests se saltan con setuptools 68)
NO_MKDOCS_2_WARNING=1 $V/mkdocs build --strict -d /tmp/claude-0/s/429404207461/scratchpad/site   # 0 warnings
$V/python -m build --outdir /tmp/claude-0/s/429404207461/scratchpad/dist && $V/twine check --strict /tmp/claude-0/s/429404207461/scratchpad/dist/*
/tmp/claude-0/s/429404207461/scratchpad/arch3/al/bin/actionlint   # sin salida
$V/python scripts/execute_notebook.py && git diff --stat quickstart.ipynb   # sin cambios (salvo plataforma)
```

Además: `git status` no muestra `site/`, `dist/`, `build/` ni `*.egg-info` versionados.

## 32. Decisiones abiertas (Fase 3, con default elegido)

1. **Sin `ruff format`** (diff medido: 34/52 archivos, ~1 190 líneas). Alternativa: aplicarlo en un PR aparte solo
   de formato y añadir `ruff format --check` a CI.
2. **mypy `strict` sin `warn_return_any`**. Alternativa: strict completo con `cast` en los 15 retornos de numpy.
3. **`DESIGN.md` fuera del sitio** (español, interno). Alternativa: sección "Development" con aviso de idioma.
4. **Notebook en inglés**, como README y docs. Alternativa: versión en español aparte (`quickstart_es.ipynb`).
5. **Licencia SPDX + setuptools ≥ 77** (evita la deprecación con fecha 2027-02-18). Alternativa: mantener la forma
   antigua hasta entonces (permitiría `setuptools>=61`).
6. **Compatibilidad bit a bit en otras plataformas/versiones de numpy** (resuelta tras el primer CI del PR #3):
   el golden (Linux x86-64 con AVX-512, numpy 2.5) difiere en el último ulp en macOS arm64, Windows y runners x86
   sin AVX-512 (libm, BLAS y kernels SIMD distintos). Peor diferencia relativa medida en `fun`: 8.9e-14, sin
   divergencia de trayectoria (mismos `nit`/`nfev`/expresiones GP). Decisión: `test_compat_v1_0.py` compara floats
   con `rtol=1e-9, atol=1e-12` (exacto de hecho en la plataforma del golden) y enteros/status/expresiones exactos; un
   test adicional comprueba en cada plataforma que defaults implícitos, explícitos y API de clases son idénticos bit
   a bit entre sí. Se descarta `skipif` por plataforma (dejaría macOS/Windows sin cobertura) y el fingerprint de
   `exp/sin/cos/power` (no cubre BLAS). La documentación precisa "bit a bit en la misma plataforma".
7. **Sin job de dependencias mínimas** (`numpy==1.24` en 3.11). Alternativa: añadirlo cuando haya CI estable.
8. **Actions fijadas a major tag** (no a SHA) + dependabot mensual. Las majors no se pudieron verificar en línea desde
   este entorno (sin acceso a la API de GitHub); se eligieron majors existentes y ampliamente usadas.
9. **Fallback de Colab a `main`** de GitHub (no a un tag). Tras publicar 1.1.0 en PyPI la rama de fallback deja de
   usarse.
10. **`Development Status :: 5 - Production/Stable`** (API 1.x estable con SemVer). Alternativa: `4 - Beta`.
11. **Sin versionado de docs** (mike): un solo sitio que sigue a `main`.
12. **README con `3.11+` en badge estático** (el de `pypi/pyversions` mostraría la 0.4.1 hasta publicar).
