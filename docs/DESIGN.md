# RelaxGEN 1.0 — Especificación de diseño (Fase 1)

Contrato único entre QA (`tests/`) e Implementación (`relaxgen/`, `pyproject.toml`, `.gitignore`, README).
Si algo no está aquí, la Implementación elige y QA **no** lo prueba. Las palabras "DEBE" son normativas.

## 1. Principios, responsabilidades y layout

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
