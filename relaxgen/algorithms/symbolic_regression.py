"""Symbolic regression with tree-based genetic programming."""

from __future__ import annotations

import numbers
from typing import Callable

import numpy as np
from numpy.typing import ArrayLike

from ..core.log import LOGGER, setup_verbose
from ..core.rng import SeedType, make_rng, validate_seed
from ..core.validation import check_float, check_int, check_verbose


def protected_div(a: float | np.ndarray, b: float | np.ndarray) -> float | np.ndarray:
    """Return ``a / b`` where ``|b| > 1e-3`` and ``1.0`` elsewhere."""
    with np.errstate(all="ignore"):
        out = np.where(np.abs(b) > 1e-3, np.divide(a, b), 1.0)
    return float(out) if out.ndim == 0 else out


OPERATORS: dict[str, Callable] = {
    "+": np.add,
    "-": np.subtract,
    "*": np.multiply,
    "/": protected_div,
}


def _is_constant(value: object) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


class Node:
    """Node of an expression tree.

    Parameters
    ----------
    value : str or float
        An operator key of ``OPERATORS``, the variable ``"x"`` or a numeric constant.
    children : list of Node, optional
        Operands (two for binary operators, none for terminals).

    Examples
    --------
    >>> tree = Node("+", [Node("x"), Node(3.0)])
    >>> tree.to_string()
    '(x + 3)'
    >>> float(tree.evaluate(2.0))
    5.0
    """

    def __init__(self, value: str | float, children: list[Node] | None = None) -> None:
        self.value = value
        self.children: list[Node] = list(children) if children else []

    def evaluate(self, x: float | np.ndarray) -> float | np.ndarray:
        """Evaluate the expression at ``x`` (scalar or array)."""
        if _is_constant(self.value):
            return float(self.value) if np.ndim(x) == 0 else np.full(np.shape(x), float(self.value))
        if self.value == "x":
            return x
        if self.value in OPERATORS:
            args = [child.evaluate(x) for child in self.children]
            with np.errstate(all="ignore"):
                return OPERATORS[self.value](*args)
        raise ValueError(f"unknown node value: {self.value!r}")

    def copy(self) -> Node:
        """Return a deep copy of the subtree."""
        return Node(self.value, [child.copy() for child in self.children])

    def to_string(self) -> str:
        """Return the expression as a readable string."""
        if _is_constant(self.value):
            return f"{self.value:.4g}"
        if self.value in OPERATORS and len(self.children) == 2:
            left, right = (child.to_string() for child in self.children)
            return f"({left} {self.value} {right})"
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


def _validate_x(X: ArrayLike) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 2 and X.shape[1] == 1:
        X = X[:, 0]
    if X.ndim != 1:
        raise ValueError(f"X must have shape (n,) or (n, 1), got shape {X.shape}")
    return X


class SymbolicRegressor:
    """Symbolic regression of ``y = f(x)`` by genetic programming.

    Parameters
    ----------
    population_size : int, default 200
        Number of trees (>= 2).
    generations : int, default 50
        Number of generations (>= 1).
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
    seed : int, numpy.random.Generator or None, default None
        Random seed.
    verbose : bool or int, default False
        Log progress every 10 (``True``) or ``N`` generations.

    Attributes
    ----------
    best_tree_ : Node
        Best expression tree found.
    expression_ : str
        ``best_tree_`` as a string.
    fitness_ : float
        Penalized fitness of ``best_tree_``.
    history_ : numpy.ndarray
        Best-so-far penalized fitness per generation, shape ``(generations + 1,)``.
    n_features_in_ : int
        Number of input features (always 1).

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
        self.seed = validate_seed(seed)
        self._log_every = check_verbose(verbose)
        self.verbose = verbose

    @staticmethod
    def _check_constant_range(value: object) -> tuple[float, float]:
        try:
            low, high = value  # type: ignore[misc]
        except (TypeError, ValueError) as exc:
            raise TypeError("constant_range must be a pair of numbers (low, high)") from exc
        for v in (low, high):
            if isinstance(v, (bool, np.bool_)) or not isinstance(v, numbers.Real):
                raise TypeError("constant_range must be a pair of numbers (low, high)")
        low, high = float(low), float(high)
        if not (np.isfinite(low) and np.isfinite(high)) or low >= high:
            raise ValueError("constant_range must be finite and satisfy low < high")
        return (low, high)

    def _terminal(self, rng: np.random.Generator) -> Node:
        if rng.random() < 0.5:
            return Node("x")
        return Node(float(rng.uniform(*self.constant_range)))

    def _random_tree(self, depth: int, method: str, rng: np.random.Generator) -> Node:
        if depth == 0 or (method == "grow" and rng.random() < 0.3):
            return self._terminal(rng)
        ops = list(OPERATORS)
        op = ops[rng.integers(len(ops))]
        return Node(op, [self._random_tree(depth - 1, method, rng) for _ in range(2)])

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

    def _mutate(self, tree: Node, rng: np.random.Generator) -> Node:
        child = tree.copy()
        nodes = child.get_all_nodes()
        target = nodes[rng.integers(len(nodes))]
        subtree = self._random_tree(int(rng.integers(0, self.max_depth // 2 + 1)), "grow", rng)
        target.value, target.children = subtree.value, subtree.children
        return child

    def _limit(self, child: Node, parent: Node) -> Node:
        return child if child.get_depth() <= self.max_depth else parent.copy()

    def fit(self, X: ArrayLike, y: ArrayLike) -> SymbolicRegressor:
        """Evolve an expression that fits ``y`` as a function of ``X``.

        Parameters
        ----------
        X : array_like
            Inputs of shape ``(n,)`` or ``(n, 1)``.
        y : array_like
            Targets of shape ``(n,)``.

        Returns
        -------
        SymbolicRegressor
            The fitted estimator.
        """
        X = _validate_x(X)
        y = np.asarray(y, dtype=np.float64)
        if y.ndim != 1 or y.shape[0] != X.shape[0]:
            raise ValueError(f"y must have shape ({X.shape[0]},), got shape {y.shape}")
        if X.shape[0] == 0:
            raise ValueError("X and y must contain at least one sample")
        if not (np.all(np.isfinite(X)) and np.all(np.isfinite(y))):
            raise ValueError("X and y must contain only finite values")

        rng = make_rng(self.seed)
        N, G = self.population_size, self.generations
        if self._log_every:
            setup_verbose()
            LOGGER.info("SymbolicRegressor: population_size=%d, generations=%d", N, G)

        population = []
        for _ in range(N):
            depth = int(rng.integers(1, self.max_depth + 1))
            method = "full" if rng.random() < 0.5 else "grow"
            population.append(self._random_tree(depth, method, rng))
        fitness = np.array([self._fitness(t, X, y) for t in population])

        i = int(np.argmin(fitness))
        best, best_fitness = population[i].copy(), float(fitness[i])
        history = [best_fitness]
        self._log(0, best_fitness)

        for k in range(1, G + 1):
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
                        child = self._limit(self._mutate(child, rng), child)
                    offspring.append(child)
            population = offspring[:N]
            fitness = np.array([self._fitness(t, X, y) for t in population])

            i = int(np.argmin(fitness))
            if fitness[i] < best_fitness:
                best, best_fitness = population[i].copy(), float(fitness[i])
            history.append(best_fitness)
            self._log(k, best_fitness)

        self.best_tree_ = best
        self.expression_ = best.to_string()
        self.fitness_ = best_fitness
        self.history_ = np.array(history, dtype=np.float64)
        self.n_features_in_ = 1
        if self._log_every:
            LOGGER.info("SymbolicRegressor finished: %s (fitness = %.6g)", self.expression_,
                        self.fitness_)
        return self

    def _log(self, generation: int, value: float) -> None:
        if self._log_every and (generation % self._log_every == 0 or generation == self.generations):
            LOGGER.info("SymbolicRegressor generation %d/%d: best fitness = %.6g", generation,
                        self.generations, value)

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Evaluate the best expression at ``X`` (shape ``(n,)`` or ``(n, 1)``)."""
        if not hasattr(self, "best_tree_"):
            raise RuntimeError("This SymbolicRegressor instance is not fitted yet")
        X = _validate_x(X)
        out = np.asarray(self.best_tree_.evaluate(X), dtype=np.float64)
        return np.array(np.broadcast_to(out, X.shape), dtype=np.float64)

    def __str__(self) -> str:
        return getattr(self, "expression_", None) or object.__repr__(self)
