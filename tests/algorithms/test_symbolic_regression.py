import random
import warnings

import numpy as np
import pytest

import relaxgen.algorithms.symbolic_regression as sr_module
from relaxgen import SymbolicRegressor
from relaxgen.algorithms import OPERATORS, Node, protected_div


def linear_data():
    x = np.linspace(-10, 10, 30)
    return x, 2 * x + 3


def quadratic_data():
    x = np.linspace(-5, 5, 40)
    return x, x**2 + 2 * x + 1 + np.random.default_rng(42).normal(0, 0.5, 40)


# ---------------------------------------------------------------- module surface


def test_module_surface():
    assert sr_module.Node is Node
    assert sr_module.protected_div is protected_div
    assert set(OPERATORS) == {"+", "-", "*", "/"}
    assert OPERATORS["/"] is protected_div
    assert OPERATORS["+"] is np.add
    assert not hasattr(sr_module, "TERMINALS")
    assert not hasattr(sr_module, "alg_gp")


# ---------------------------------------------------------------- protected_div


def test_protected_div_scalars():
    assert protected_div(10, 2) == 5
    assert protected_div(-10, 2) == -5
    assert protected_div(10, -2) == -5
    assert protected_div(10, 0.002) == pytest.approx(5000)
    assert isinstance(protected_div(10, 2), float)


@pytest.mark.parametrize("b", [0, 0.0, 1e-4, -1e-4, 1e-3, -1e-3])
def test_protected_div_small_denominator(b):
    assert protected_div(10, b) == 1.0


def test_protected_div_vectorized():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = protected_div(np.array([10.0, 10.0, 10.0, -6.0]), np.array([2.0, 0.0, 1e-4, 3.0]))
    np.testing.assert_array_equal(out, [5.0, 1.0, 1.0, -2.0])


# ---------------------------------------------------------------- Node


def test_node_creation():
    assert Node(5).value == 5 and Node(5).children == []
    assert Node("x").value == "x"
    node = Node("+", [Node(3), Node(4)])
    assert node.value == "+" and len(node.children) == 2


def test_evaluate_constant_scalar_and_array():
    node = Node(10)
    assert node.evaluate(5) == 10
    assert isinstance(node.evaluate(5), float)
    out = node.evaluate(np.array([1.0, 2.0, 3.0]))
    assert isinstance(out, np.ndarray) and out.shape == (3,)
    np.testing.assert_array_equal(out, [10.0, 10.0, 10.0])


def test_evaluate_variable():
    node = Node("x")
    assert node.evaluate(-3) == -3
    np.testing.assert_array_equal(node.evaluate(np.array([1.0, 2.0])), [1.0, 2.0])


@pytest.mark.parametrize("op, expected", [("+", 7), ("-", -1), ("*", 12), ("/", 0.75)])
def test_evaluate_operators(op, expected):
    assert Node(op, [Node(3), Node(4)]).evaluate(999) == pytest.approx(expected)


def test_evaluate_protected_division():
    assert Node("/", [Node(10), Node(0)]).evaluate(0) == 1


def test_evaluate_nested_tree():
    tree = Node("*", [Node("+", [Node("x"), Node(2)]), Node(3)])
    assert tree.evaluate(0) == 6
    assert tree.evaluate(5) == 21
    np.testing.assert_array_equal(tree.evaluate(np.array([0.0, 1.0, 5.0])), [6.0, 9.0, 21.0])
    nested = Node("-", [Node("*", [Node("+", [Node(2), Node(3)]), Node(4)]), Node(5)])
    assert nested.evaluate(999) == 15


def test_evaluate_overflow_has_no_warning():
    tree = Node("*", [Node(1e300), Node(1e300)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isinf(tree.evaluate(np.array([1.0, 2.0]))).all()


@pytest.mark.parametrize("node", [Node("^", [Node(1), Node(2)]), Node("y")])
def test_evaluate_unknown_value(node):
    with pytest.raises(ValueError):
        node.evaluate(1.0)


def test_copy_is_deep():
    left, right = Node(3), Node(4)
    original = Node("+", [left, right])
    copied = original.copy()
    assert copied is not original
    assert copied.children[0] is not left
    copied.value = "-"
    copied.children[0].value = 100
    assert original.value == "+" and left.value == 3


def test_to_string():
    assert Node("+", [Node(3), Node(4)]).to_string() == "(3 + 4)"
    assert Node("*", [Node("+", [Node("x"), Node(2)]), Node(3)]).to_string() == "((x + 2) * 3)"
    assert Node(3.14159265).to_string() == "3.142"
    assert Node(-0.000123456).to_string() == "-0.0001235"
    assert Node("x").to_string() == "x"


def test_size_depth_and_nodes():
    leaf = Node(5)
    assert leaf.get_size() == 1 and leaf.get_depth() == 0
    left, right = Node(3), Node(4)
    tree = Node("+", [left, right])
    assert tree.get_size() == 3 and tree.get_depth() == 1
    assert tree.get_all_nodes() == [tree, left, right]
    deep = Node("*", [Node("+", [Node(2), Node(3)]), Node(4)])
    assert deep.get_size() == 5 and deep.get_depth() == 2
    nodes = deep.get_all_nodes()
    assert [n.value for n in nodes] == ["*", "+", 2, 3, 4]
    assert leaf.get_all_nodes() == [leaf]


# ---------------------------------------------------------------- validation

TYPE_ERRORS = [
    {"population_size": 2.0},
    {"generations": "1"},
    {"max_depth": 3.0},
    {"tournament_size": None},
    {"crossover_rate": "x"},
    {"mutation_rate": None},
    {"parsimony_coefficient": "0"},
    {"constant_range": 5},
    {"constant_range": ("a", "b")},
    {"constant_range": (1.0, 2.0, 3.0)},
]

VALUE_ERRORS = [
    {"population_size": 1},
    {"generations": 0},
    {"max_depth": 0},
    {"max_depth": 13},
    {"tournament_size": 1},
    {"population_size": 10, "tournament_size": 11},
    {"crossover_rate": 1.5},
    {"mutation_rate": -0.1},
    {"parsimony_coefficient": -1.0},
    {"constant_range": (5.0, -5.0)},
    {"constant_range": (1.0, 1.0)},
    {"constant_range": (0.0, np.inf)},
]


@pytest.mark.parametrize("kwargs", TYPE_ERRORS, ids=str)
def test_type_errors(kwargs):
    with pytest.raises(TypeError):
        SymbolicRegressor(**kwargs)


@pytest.mark.parametrize("kwargs", VALUE_ERRORS, ids=str)
def test_value_errors(kwargs):
    with pytest.raises(ValueError):
        SymbolicRegressor(**kwargs)


def test_keyword_only():
    with pytest.raises(TypeError):
        SymbolicRegressor(100)


def test_valid_boundary_values():
    SymbolicRegressor(population_size=2, tournament_size=2, max_depth=1, parsimony_coefficient=0.0)
    SymbolicRegressor(max_depth=12, crossover_rate=0.0, mutation_rate=1.0, constant_range=(-1, 1))


# ---------------------------------------------------------------- fit / predict


def small_model(**kw):
    params = dict(population_size=30, generations=5, max_depth=3, seed=0)
    params.update(kw)
    return SymbolicRegressor(**params)


def test_fit_returns_self_and_sets_attributes():
    x, y = linear_data()
    model = small_model()
    assert model.fit(x, y) is model
    assert isinstance(model.best_tree_, Node)
    assert isinstance(model.expression_, str)
    assert str(model) == model.expression_
    assert model.n_features_in_ == 1
    assert model.history_.shape == (6,)
    assert model.history_.dtype == np.float64
    assert np.all(np.diff(model.history_) <= 0)
    assert model.fitness_ == model.history_[-1]
    assert model.best_tree_.get_depth() <= 3


def test_fitness_matches_best_tree():
    x, y = linear_data()
    model = small_model(parsimony_coefficient=0.01).fit(x, y)
    pred = model.best_tree_.evaluate(x)
    expected = np.mean((pred - y) ** 2) + 0.01 * model.best_tree_.get_size()
    assert model.fitness_ == pytest.approx(expected, rel=1e-9)
    np.testing.assert_allclose(model.predict(x), pred)


def test_predict_shapes():
    x, y = linear_data()
    model = small_model().fit(x.reshape(-1, 1), y)
    out = model.predict(x)
    assert out.shape == (30,) and out.dtype == np.float64
    np.testing.assert_array_equal(model.predict(x.reshape(-1, 1)), out)
    assert model.predict(np.array([1.0])).shape == (1,)


def test_predict_constant_tree_returns_full_array():
    x = np.linspace(0, 1, 10)
    model = small_model(generations=3).fit(x, np.full(10, 4.0))
    assert model.predict(x).shape == (10,)


def test_str_before_fit():
    assert "SymbolicRegressor" in str(SymbolicRegressor())


def test_predict_before_fit():
    with pytest.raises(RuntimeError, match="This SymbolicRegressor instance is not fitted yet"):
        SymbolicRegressor().predict(np.array([1.0, 2.0]))


@pytest.mark.parametrize(
    "X, y",
    [
        (np.zeros((5, 2)), np.zeros(5)),
        (np.zeros((5, 1, 1)), np.zeros(5)),
        (np.zeros(5), np.zeros(4)),
        (np.zeros(0), np.zeros(0)),
        (np.array([0.0, np.nan, 1.0]), np.zeros(3)),
        (np.zeros(3), np.array([0.0, np.inf, 1.0])),
    ],
)
def test_fit_invalid_data(X, y):
    with pytest.raises(ValueError):
        small_model().fit(X, y)


def test_predict_invalid_shape():
    x, y = linear_data()
    model = small_model(generations=1).fit(x, y)
    with pytest.raises(ValueError):
        model.predict(np.zeros((3, 2)))


def test_single_data_point():
    model = small_model(population_size=10, generations=3).fit(np.array([5.0]), np.array([25.0]))
    assert np.isfinite(model.fitness_)
    assert model.predict(np.array([5.0])).shape == (1,)


def test_reproducible():
    x, y = quadratic_data()
    m1 = small_model(seed=7).fit(x, y)
    random.seed(1)
    np.random.seed(1)
    m2 = small_model(seed=7).fit(x, y)
    assert m1.expression_ == m2.expression_
    np.testing.assert_array_equal(m1.history_, m2.history_)
    m3 = m1.fit(x, y)
    np.testing.assert_array_equal(m3.history_, m2.history_)


# ---------------------------------------------------------------- convergence (DESIGN §8)


def test_linear_target():
    x, y = linear_data()
    model = SymbolicRegressor(population_size=200, generations=30, max_depth=4, seed=42).fit(x, y)
    assert np.mean((model.predict(x) - y) ** 2) < 0.1 * np.var(y)


def test_quadratic_target():
    x, y = quadratic_data()
    model = SymbolicRegressor(population_size=200, generations=30, seed=42).fit(x, y)
    assert np.mean((model.predict(x) - y) ** 2) < 0.1 * np.var(y)
