"""Symbolic regression with tree-based genetic programming."""

from __future__ import annotations

import numbers
import re
from collections.abc import Callable, Iterable, Sequence
from typing import Any, cast

import numpy as np
from numpy.typing import ArrayLike

from ..core.log import LOGGER, setup_verbose
from ..core.rng import SeedType, make_rng, validate_seed
from ..core.state import RegressionState, readonly
from ..core.tracking import call_callback, stagnated
from ..core.validation import check_float, check_int, check_stopping, check_verbose

_VARIABLE = re.compile(r"x(0|[1-9][0-9]*)")


def _scalar_or_array(out: np.ndarray) -> float | np.ndarray:
    return float(out) if np.ndim(out) == 0 else out


def protected_div(a: float | np.ndarray, b: float | np.ndarray) -> float | np.ndarray:
    """Return ``a / b`` where ``|b| > 1e-3`` and ``1.0`` elsewhere."""
    with np.errstate(all="ignore"):
        out = np.where(np.abs(b) > 1e-3, np.divide(a, b), 1.0)
    return _scalar_or_array(out)


def protected_exp(a: float | np.ndarray) -> float | np.ndarray:
    """Return ``exp(min(a, 100))``."""
    with np.errstate(all="ignore"):
        return _scalar_or_array(np.exp(np.minimum(a, 100.0)))


def protected_log(a: float | np.ndarray) -> float | np.ndarray:
    """Return ``log(|a|)`` where ``|a| > 1e-3`` and ``0.0`` elsewhere."""
    with np.errstate(all="ignore"):
        abs_a = np.abs(a)
        return _scalar_or_array(np.where(abs_a > 1e-3, np.log(abs_a), 0.0))


def protected_sqrt(a: float | np.ndarray) -> float | np.ndarray:
    """Return ``sqrt(|a|)``."""
    with np.errstate(all="ignore"):
        return _scalar_or_array(np.sqrt(np.abs(a)))


OPERATORS: dict[str, Callable[..., Any]] = {
    "+": np.add,
    "-": np.subtract,
    "*": np.multiply,
    "/": protected_div,
}

UNARY_OPERATORS: dict[str, Callable[..., Any]] = {
    "sin": np.sin,
    "cos": np.cos,
    "exp": protected_exp,
    "log": protected_log,
    "sqrt": protected_sqrt,
    "neg": np.negative,
}

DEFAULT_FUNCTION_SET = ("+", "-", "*", "/")


def _is_constant(value: object) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def _variable_index(value: object) -> int | None:
    if value == "x":
        return 0
    if isinstance(value, str):
        match = _VARIABLE.fullmatch(value)
        if match:
            return int(match.group(1))
    return None


def _arity(op: str) -> int:
    return 2 if op in OPERATORS else 1


class Node:
    """Node of an expression tree.

    Parameters
    ----------
    value : str or float
        An operator of ``OPERATORS`` (binary) or ``UNARY_OPERATORS``, a variable (``"x"``,
        ``"x0"``, ``"x1"``, ...) or a numeric constant. ``"x"`` is an alias of ``"x0"``.
    children : list of Node, optional
        Operands (as many as the operator's arity, none for terminals).

    Examples
    --------
    >>> tree = Node("+", [Node("x"), Node(3.0)])
    >>> tree.to_string()
    '(x + 3)'
    >>> float(tree.evaluate(2.0))
    5.0
    >>> Node("sin", [Node("x1")]).to_string(["a", "b"])
    'sin(b)'
    """

    def __init__(self, value: str | float, children: list[Node] | None = None) -> None:
        self.value = value
        self.children: list[Node] = list(children) if children else []

    def evaluate(self, x: float | np.ndarray) -> float | np.ndarray:
        """Evaluate the expression at ``x``: a scalar, a 1-D array (one variable) or ``(n, k)``."""
        two_d = np.ndim(x) == 2
        if _is_constant(self.value):
            if two_d:
                return np.full(np.shape(x)[0], float(self.value))
            return float(self.value) if np.ndim(x) == 0 else np.full(np.shape(x), float(self.value))
        j = _variable_index(self.value)
        if j is not None:
            k = np.shape(x)[1] if two_d else 1
            if j >= k:
                raise ValueError(f"variable 'x{j}' is out of range for {k} features")
            return cast(np.ndarray, x)[:, j] if two_d else x
        if self.value in OPERATORS or self.value in UNARY_OPERATORS:
            arity = _arity(self.value)
            if len(self.children) != arity:
                raise ValueError(f"operator {self.value!r} expects {arity} operand(s), "
                                 f"got {len(self.children)}")
            func = OPERATORS[self.value] if arity == 2 else UNARY_OPERATORS[self.value]
            args = [child.evaluate(x) for child in self.children]
            with np.errstate(all="ignore"):
                return func(*args)
        raise ValueError(f"unknown node value: {self.value!r}")

    def copy(self) -> Node:
        """Return a deep copy of the subtree."""
        return Node(self.value, [child.copy() for child in self.children])

    def to_string(self, feature_names: Sequence[str] | None = None) -> str:
        """Return the expression as a readable string, optionally naming the variables."""
        if _is_constant(self.value):
            return f"{self.value:.4g}"
        j = _variable_index(self.value)
        if j is not None:
            return feature_names[j] if feature_names is not None else str(self.value)
        if self.value in OPERATORS and len(self.children) == 2:
            left, right = (child.to_string(feature_names) for child in self.children)
            return f"({left} {self.value} {right})"
        if self.value in UNARY_OPERATORS and len(self.children) == 1:
            return f"{self.value}({self.children[0].to_string(feature_names)})"
        return str(self.value)

    def get_size(self) -> int:
        """Return the number of nodes in the subtree."""
        return 1 + sum(child.get_size() for child in self.children)

    def get_depth(self) -> int:
        """Return the depth of the subtree (a leaf has depth 0)."""
        return 1 + max(child.get_depth() for child in self.children) if self.children else 0

    def get_all_nodes(self) -> list[Node]:
        """Return all nodes in pre-order, root first."""
        nodes = [self]
        for child in self.children:
            nodes.extend(child.get_all_nodes())
        return nodes

    def __repr__(self) -> str:
        return f"Node({self.to_string()!r})"


def _as_2d(X: ArrayLike) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        return X[:, None]
    if X.ndim != 2 or X.shape[1] < 1:
        raise ValueError("X must have shape (n,) or (n, k)")
    return X


def _check_function_set(value: object) -> tuple[str, ...]:
    if isinstance(value, str):
        raise TypeError("function_set must be a sequence of operator names, not a str")
    try:
        items = tuple(cast(Iterable[str], value))
    except TypeError as exc:
        raise TypeError("function_set must be a sequence of operator names") from exc
    if not all(isinstance(op, str) for op in items):
        raise TypeError("function_set must contain only strings")
    valid = list(OPERATORS) + list(UNARY_OPERATORS)
    if not items or len(set(items)) != len(items) or any(op not in valid for op in items):
        raise ValueError("function_set must be a non-empty sequence of unique operators from "
                         f"{', '.join(map(repr, valid))}, got {items!r}")
    return items


def _check_feature_names(value: object, k: int) -> tuple[str, ...]:
    if value is None:
        return ("x",) if k == 1 else tuple(f"x{j}" for j in range(k))
    if isinstance(value, str):
        raise TypeError("feature_names must be a sequence of strings, not a str")
    try:
        names = tuple(cast(Iterable[str], value))
    except TypeError as exc:
        raise TypeError("feature_names must be a sequence of strings") from exc
    if not all(isinstance(n, str) for n in names):
        raise TypeError("feature_names must contain only strings")
    if len(names) != k or len(set(names)) != k or not all(names):
        raise ValueError("feature_names must contain k unique non-empty strings")
    return names


class SymbolicRegressor:
    """Symbolic regression of ``y = f(X)`` by genetic programming.

    Parameters
    ----------
    population_size : int, default 200
        Number of trees (>= 2).
    generations : int, default 50
        Maximum number of generations (>= 1).
    max_depth : int, default 5
        Maximum tree depth, in ``[1, 12]``.
    tournament_size : int, default 3
        Tournament size, in ``[2, population_size]``.
    crossover_rate : float, default 0.9
        Probability of subtree crossover for each pair of parents.
    mutation_rate : float, default 0.1
        Probability of subtree mutation for each child.
    parsimony_coefficient : float, default 0.001
        Penalty per node added to the mean squared error.
    constant_range : tuple of float, default (-5.0, 5.0)
        Range of the random constants.
    function_set : sequence of str, default ("+", "-", "*", "/")
        Operators available to the trees: any of ``"+"``, ``"-"``, ``"*"``, ``"/"`` and the
        protected unary functions ``"sin"``, ``"cos"``, ``"exp"``, ``"log"``, ``"sqrt"``, ``"neg"``.
    target : float or None, default None
        Stop once the best penalized fitness is ``<= target``.
    patience : int or None, default None
        Stop when the best fitness improved by at most ``tol`` in this many generations.
    tol : float, default 0.0
        Absolute improvement tolerance used with ``patience``.
    seed : int, numpy.random.Generator or None, default None
        Random seed.
    verbose : bool or int, default False
        Log progress every 10 (``True``) or ``N`` generations.

    Attributes
    ----------
    best_tree_ : Node
        Best expression tree found.
    expression_ : str
        ``best_tree_`` as a string, using ``feature_names_in_``.
    fitness_ : float
        Penalized fitness of ``best_tree_``.
    history_ : numpy.ndarray
        Best-so-far penalized fitness per generation, shape ``(n_generations_ + 1,)``.
    n_features_in_ : int
        Number of input features ``k``.
    feature_names_in_ : tuple of str
        Names of the input features.
    n_generations_ : int
        Number of completed generations.
    stop_reason_ : str
        ``"max_generations"``, ``"target"``, ``"stagnation"`` or ``"callback"``.

    Examples
    --------
    >>> import numpy as np
    >>> from relaxgen import SymbolicRegressor
    >>> x = np.linspace(-10, 10, 30)
    >>> model = SymbolicRegressor(population_size=200, generations=30, max_depth=4, seed=0)
    >>> model = model.fit(x, 2 * x + 3)
    >>> y_pred = model.predict(x)
    """

    def __init__(self, *, population_size: int = 200, generations: int = 50, max_depth: int = 5,
                 tournament_size: int = 3, crossover_rate: float = 0.9, mutation_rate: float = 0.1,
                 parsimony_coefficient: float = 0.001,
                 constant_range: tuple[float, float] = (-5.0, 5.0),
                 function_set: Sequence[str] = DEFAULT_FUNCTION_SET,
                 target: float | None = None, patience: int | None = None, tol: float = 0.0,
                 seed: SeedType = None, verbose: bool | int = False) -> None:
        self.population_size = check_int("population_size", population_size, min_value=2)
        self.generations = check_int("generations", generations, min_value=1)
        self.max_depth = check_int("max_depth", max_depth, min_value=1, max_value=12)
        self.tournament_size = check_int("tournament_size", tournament_size, min_value=2,
                                         max_value=self.population_size)
        self.crossover_rate = check_float("crossover_rate", crossover_rate, low=0.0, high=1.0)
        self.mutation_rate = check_float("mutation_rate", mutation_rate, low=0.0, high=1.0)
        self.parsimony_coefficient = check_float("parsimony_coefficient", parsimony_coefficient,
                                                 low=0.0)
        self.constant_range = self._check_constant_range(constant_range)
        self.function_set = _check_function_set(function_set)
        self.target, self.patience, self.tol = check_stopping(target=target, patience=patience, tol=tol)
        self.seed = validate_seed(seed)
        self._log_every = check_verbose(verbose)
        self.verbose = verbose

    @staticmethod
    def _check_constant_range(value: object) -> tuple[float, float]:
        try:
            low, high = cast(tuple[Any, Any], value)
        except (TypeError, ValueError) as exc:
            raise TypeError("constant_range must be a pair of numbers (low, high)") from exc
        for v in (low, high):
            if isinstance(v, (bool, np.bool_)) or not isinstance(v, numbers.Real):
                raise TypeError("constant_range must be a pair of numbers (low, high)")
        low, high = float(low), float(high)
        if not (np.isfinite(low) and np.isfinite(high)) or low >= high:
            raise ValueError("constant_range must be finite and satisfy low < high")
        return (low, high)

    def _terminal(self, rng: np.random.Generator, k: int) -> Node:
        if rng.random() < 0.5:
            return Node("x") if k == 1 else Node(f"x{rng.integers(k)}")
        return Node(float(rng.uniform(*self.constant_range)))

    def _random_tree(self, depth: int, method: str, rng: np.random.Generator, k: int) -> Node:
        if depth == 0 or (method == "grow" and rng.random() < 0.3):
            return self._terminal(rng, k)
        ops = list(self.function_set)
        op = ops[rng.integers(len(ops))]
        return Node(op, [self._random_tree(depth - 1, method, rng, k) for _ in range(_arity(op))])

    def _fitness(self, tree: Node, X: np.ndarray, y: np.ndarray) -> float:
        pred = np.broadcast_to(np.asarray(tree.evaluate(X), dtype=np.float64), y.shape)
        if not np.all(np.isfinite(pred)):
            return np.inf
        with np.errstate(all="ignore"):
            mse = float(np.mean((pred - y) ** 2))
        if not np.isfinite(mse):
            return np.inf
        return mse + self.parsimony_coefficient * tree.get_size()

    def _tournament(self, fitness: np.ndarray, rng: np.random.Generator) -> int:
        candidates = rng.choice(fitness.shape[0], self.tournament_size, replace=False)
        return int(candidates[np.argmin(fitness[candidates])])

    def _crossover(self, a: Node, b: Node, rng: np.random.Generator) -> tuple[Node, Node]:
        c1, c2 = a.copy(), b.copy()
        nodes1, nodes2 = c1.get_all_nodes(), c2.get_all_nodes()
        n1 = nodes1[rng.integers(len(nodes1))]
        n2 = nodes2[rng.integers(len(nodes2))]
        n1.value, n1.children, n2.value, n2.children = n2.value, n2.children, n1.value, n1.children
        return c1, c2

    def _mutate(self, tree: Node, rng: np.random.Generator, k: int) -> Node:
        child = tree.copy()
        nodes = child.get_all_nodes()
        target = nodes[rng.integers(len(nodes))]
        subtree = self._random_tree(int(rng.integers(0, self.max_depth // 2 + 1)), "grow", rng, k)
        target.value, target.children = subtree.value, subtree.children
        return child

    def _limit(self, child: Node, parent: Node) -> Node:
        return child if child.get_depth() <= self.max_depth else parent.copy()

    def _record(self, generation: int, best: Node, history: list[float], names: tuple[str, ...],
                callback: Callable[[RegressionState], bool | None] | None) -> str | None:
        fitness = history[-1]
        if self._log_every and (generation % self._log_every == 0 or generation == self.generations):
            LOGGER.info("SymbolicRegressor generation %d/%d: best fitness = %.6g", generation,
                        self.generations, fitness)
        if callback is not None:
            state = RegressionState(generation=generation,
                                    expression=best.to_string(names),
                                    fitness=fitness, best_tree=best.copy(),
                                    history=readonly(history))
            if call_callback(callback, state):
                return "callback"
        if self.target is not None and fitness <= self.target:
            return "target"
        if stagnated(history, None, generation, self.patience, self.tol):
            return "stagnation"
        return None

    def fit(self, X: ArrayLike, y: ArrayLike, *, feature_names: Sequence[str] | None = None,
            callback: Callable[[RegressionState], bool | None] | None = None) -> SymbolicRegressor:
        """Evolve an expression that fits ``y`` as a function of ``X``.

        Parameters
        ----------
        X : array_like
            Inputs of shape ``(n,)`` (one feature) or ``(n, k)``.
        y : array_like
            Targets of shape ``(n,)``.
        feature_names : sequence of str, optional
            Names of the ``k`` features used in ``expression_``; default ``x`` (k = 1) or
            ``x0, x1, ...``.
        callback : callable, optional
            ``callback(state)`` called after every generation with a
            [`RegressionState`][relaxgen.core.RegressionState]; returning ``True`` stops the run.

        Returns
        -------
        SymbolicRegressor
            The fitted estimator.
        """
        X = _as_2d(X)
        y = np.asarray(y, dtype=np.float64)
        if y.ndim != 1 or y.shape[0] != X.shape[0]:
            raise ValueError(f"y must have shape ({X.shape[0]},), got shape {y.shape}")
        if X.shape[0] == 0:
            raise ValueError("X and y must contain at least one sample")
        if not (np.all(np.isfinite(X)) and np.all(np.isfinite(y))):
            raise ValueError("X and y must contain only finite values")
        k = X.shape[1]
        names = _check_feature_names(feature_names, k)
        if callback is not None and not callable(callback):
            raise TypeError("callback must be callable")
        if k == 1:
            X = X[:, 0]

        rng = make_rng(self.seed)
        N, G = self.population_size, self.generations
        if self._log_every:
            setup_verbose()
            LOGGER.info("SymbolicRegressor: %d features, population_size=%d, generations=%d",
                        k, N, G)

        population = []
        for _ in range(N):
            depth = int(rng.integers(1, self.max_depth + 1))
            method = "full" if rng.random() < 0.5 else "grow"
            population.append(self._random_tree(depth, method, rng, k))
        fitness = np.array([self._fitness(t, X, y) for t in population])

        i = int(np.argmin(fitness))
        best, best_fitness = population[i].copy(), float(fitness[i])
        history = [best_fitness]
        stop = self._record(0, best, history, names, callback)

        k_done = 0
        while stop is None and k_done < G:
            k_done += 1
            offspring = [best.copy()]
            while len(offspring) < N:
                p1 = population[self._tournament(fitness, rng)]
                p2 = population[self._tournament(fitness, rng)]
                if rng.random() < self.crossover_rate:
                    c1, c2 = self._crossover(p1, p2, rng)
                    c1, c2 = self._limit(c1, p1), self._limit(c2, p2)
                else:
                    c1, c2 = p1.copy(), p2.copy()
                for child in (c1, c2):
                    if rng.random() < self.mutation_rate:
                        child = self._limit(self._mutate(child, rng, k), child)
                    offspring.append(child)
            population = offspring[:N]
            fitness = np.array([self._fitness(t, X, y) for t in population])

            i = int(np.argmin(fitness))
            if fitness[i] < best_fitness:
                best, best_fitness = population[i].copy(), float(fitness[i])
            history.append(best_fitness)
            stop = self._record(k_done, best, history, names, callback)

        self.best_tree_ = best
        self.n_features_in_ = k
        self.feature_names_in_ = names
        self.expression_ = best.to_string(names)
        self.fitness_ = best_fitness
        self.history_ = np.array(history, dtype=np.float64)
        self.n_generations_ = k_done
        self.stop_reason_ = stop or "max_generations"
        if self._log_every:
            LOGGER.info("SymbolicRegressor finished after %d generations (%s): %s (fitness = %.6g)",
                        k_done, self.stop_reason_, self.expression_, self.fitness_)
        return self

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Evaluate the best expression at ``X`` (shape ``(n,)`` or ``(n, k)``)."""
        if not hasattr(self, "best_tree_"):
            raise RuntimeError("This SymbolicRegressor instance is not fitted yet")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim not in (1, 2):
            raise ValueError("X must have shape (n,) or (n, k)")
        m = 1 if X.ndim == 1 else X.shape[1]
        if m != self.n_features_in_:
            raise ValueError(f"X has {m} features, but SymbolicRegressor was fitted with "
                             f"{self.n_features_in_} features")
        if X.ndim == 2 and m == 1:
            X = X[:, 0]
        out = np.asarray(self.best_tree_.evaluate(X), dtype=np.float64)
        return np.array(np.broadcast_to(out, X.shape[:1]), dtype=np.float64)

    def __str__(self) -> str:
        return getattr(self, "expression_", None) or object.__repr__(self)
