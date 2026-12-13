# RelaxGEN — Especificación de diseño (Fase 1: 1.0.0 · Fase 2: 1.1.0)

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
