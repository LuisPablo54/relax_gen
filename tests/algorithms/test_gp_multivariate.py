import re
import warnings

import numpy as np
import pytest

from relaxgen import SymbolicRegressor
from relaxgen.algorithms import (
    OPERATORS,
    UNARY_OPERATORS,
    Node,
    protected_div,
    protected_exp,
    protected_log,
    protected_sqrt,
)


def product_data():
    X = np.random.default_rng(0).uniform(-3, 3, size=(40, 2))
    return X, X[:, 0] * X[:, 1] + X[:, 0]


# ---------------------------------------------------------------- operators


def test_operator_tables():
    assert set(OPERATORS) == {"+", "-", "*", "/"} and OPERATORS["/"] is protected_div
    assert set(UNARY_OPERATORS) == {"sin", "cos", "exp", "log", "sqrt", "neg"}
    assert UNARY_OPERATORS["sin"] is np.sin
    assert UNARY_OPERATORS["cos"] is np.cos
    assert UNARY_OPERATORS["neg"] is np.negative
    assert UNARY_OPERATORS["exp"] is protected_exp
    assert UNARY_OPERATORS["log"] is protected_log
    assert UNARY_OPERATORS["sqrt"] is protected_sqrt


def test_protected_scalars():
    assert protected_exp(0) == 1.0
    assert protected_exp(1000.0) == np.exp(100.0)
    assert protected_log(0) == 0.0
    assert protected_log(1e-4) == 0.0
    assert protected_log(-np.e) == pytest.approx(1.0)
    assert protected_sqrt(-4) == 2.0
    assert protected_sqrt(0) == 0.0
    for fn in (protected_exp, protected_log, protected_sqrt):
        assert isinstance(fn(2.0), float)


def test_protected_arrays_without_warnings():
    a = np.array([-4.0, 0.0, 1e-4, np.e, 1e4])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        np.testing.assert_allclose(protected_sqrt(a), np.sqrt(np.abs(a)))
        np.testing.assert_allclose(protected_log(a), [np.log(4.0), 0.0, 0.0, 1.0, np.log(1e4)])
        np.testing.assert_allclose(protected_exp(a), np.exp(np.minimum(a, 100.0)))


# ---------------------------------------------------------------- Node


def test_unary_nodes():
    assert Node("sin", [Node("x")]).evaluate(0.5) == pytest.approx(np.sin(0.5))
    assert Node("neg", [Node(2.0)]).evaluate(1.0) == -2.0
    assert Node("neg", [Node("x")]).to_string() == "neg(x)"
    assert Node("sin", [Node("+", [Node("x"), Node(1)])]).to_string() == "sin((x + 1))"
    x = np.linspace(-1, 1, 5)
    np.testing.assert_allclose(Node("cos", [Node("x")]).evaluate(x), np.cos(x))
    tree = Node("sqrt", [Node("x")])
    assert tree.get_size() == 2 and tree.get_depth() == 1
    assert [n.value for n in tree.get_all_nodes()] == ["sqrt", "x"]
    copy = tree.copy()
    copy.children[0].value = 3
    assert tree.children[0].value == "x"


@pytest.mark.parametrize("node, op, a, m", [
    (Node("sin", [Node(1), Node(2)]), "sin", 1, 2),
    (Node("neg", []), "neg", 1, 0),
    (Node("+", [Node(1)]), "+", 2, 1),
    (Node("*", [Node(1), Node(2), Node(3)]), "*", 2, 3),
])
def test_wrong_arity(node, op, a, m):
    with pytest.raises(ValueError, match=re.escape(f"operator {op!r} expects {a} operand(s), got {m}")):
        node.evaluate(1.0)


def test_variables_with_2d_input():
    X = np.arange(12, dtype=float).reshape(4, 3)
    np.testing.assert_array_equal(Node("x").evaluate(X), X[:, 0])
    np.testing.assert_array_equal(Node("x0").evaluate(X), X[:, 0])
    np.testing.assert_array_equal(Node("x2").evaluate(X), X[:, 2])
    np.testing.assert_array_equal(Node(1.5).evaluate(X), np.full(4, 1.5))
    np.testing.assert_array_equal(Node("+", [Node("x1"), Node("x2")]).evaluate(X), X[:, 1] + X[:, 2])
    with pytest.raises(ValueError, match=re.escape("variable 'x3' is out of range for 3 features")):
        Node("x3").evaluate(X)


def test_variables_with_1d_input():
    x = np.array([1.0, 2.0])
    np.testing.assert_array_equal(Node("x0").evaluate(x), x)
    assert Node("x0").evaluate(3.0) == 3.0
    with pytest.raises(ValueError, match=re.escape("variable 'x1' is out of range for 1 features")):
        Node("x1").evaluate(x)
    with pytest.raises(ValueError, match=re.escape("variable 'x1' is out of range for 1 features")):
        Node("x1").evaluate(2.0)


def test_to_string_with_feature_names():
    tree = Node("+", [Node("x0"), Node("*", [Node("x1"), Node(2)])])
    assert tree.to_string() == "(x0 + (x1 * 2))"
    assert tree.to_string(["a", "b"]) == "(a + (b * 2))"
    assert Node("neg", [Node("x")]).to_string(["temp"]) == "neg(temp)"
    assert Node("x").to_string() == "x"


# ---------------------------------------------------------------- SymbolicRegressor


def test_function_set_validation():
    for bad in ("sin", ["+", 1], [None]):
        with pytest.raises(TypeError):
            SymbolicRegressor(function_set=bad)
    for bad in ([], ["+", "+"], ["pow"], ("+", "tan")):
        with pytest.raises(ValueError):
            SymbolicRegressor(function_set=bad)
    SymbolicRegressor(function_set=["neg"])
    SymbolicRegressor(function_set=("+", "-", "*", "/", "sin", "cos", "exp", "log", "sqrt", "neg"))


@pytest.mark.parametrize("function_set", [("sin", "+"), ("neg",), ("exp", "log", "sqrt", "*")])
def test_custom_function_sets(function_set):
    x = np.linspace(-2, 2, 20)
    model = SymbolicRegressor(population_size=30, generations=5, max_depth=4, function_set=function_set,
                              seed=0).fit(x, x**2)
    ops = {n.value for n in model.best_tree_.get_all_nodes() if n.children}
    assert ops <= set(function_set)
    assert model.best_tree_.get_depth() <= 4
    assert np.isfinite(model.fitness_)


def test_multivariate_fit_attributes():
    X, y = product_data()
    model = SymbolicRegressor(population_size=40, generations=5, seed=0).fit(X, y)
    assert model.n_features_in_ == 2
    assert model.feature_names_in_ == ("x0", "x1")
    assert model.expression_ == model.best_tree_.to_string(("x0", "x1"))
    assert model.predict(X).shape == (40,)
    assert model.n_generations_ == 5 and model.stop_reason_ == "max_generations"
    leaves = {n.value for n in model.best_tree_.get_all_nodes() if not n.children}
    assert "x" not in leaves


def test_single_feature_names():
    x = np.linspace(-1, 1, 10)
    model = SymbolicRegressor(population_size=20, generations=2, seed=0).fit(x.reshape(-1, 1), 2 * x)
    assert model.n_features_in_ == 1
    assert model.feature_names_in_ == ("x",)
    model = SymbolicRegressor(population_size=20, generations=2, seed=0).fit(x, 2 * x, feature_names=["speed"])
    assert model.feature_names_in_ == ("speed",)
    assert "x" not in model.expression_.replace("exp", "")
    assert model.expression_ == model.best_tree_.to_string(["speed"])


def test_feature_names_in_expression():
    X, y = product_data()
    model = SymbolicRegressor(population_size=60, generations=10, seed=0).fit(X, y, feature_names=["mass", "vel"])
    assert model.feature_names_in_ == ("mass", "vel")
    assert model.expression_ == model.best_tree_.to_string(["mass", "vel"])
    assert "x0" not in model.expression_ and "x1" not in model.expression_
    assert "mass" in model.expression_ or "vel" in model.expression_


@pytest.mark.parametrize("names, exc", [
    (["a"], ValueError),
    (["a", "a"], ValueError),
    (["a", ""], ValueError),
    (["a", "b", "c"], ValueError),
    ([1, 2], TypeError),
])
def test_invalid_feature_names(names, exc):
    X, y = product_data()
    with pytest.raises(exc):
        SymbolicRegressor(population_size=10, generations=1).fit(X, y, feature_names=names)


def test_predict_feature_count():
    X, y = product_data()
    model = SymbolicRegressor(population_size=20, generations=2, seed=0).fit(X, y)
    with pytest.raises(ValueError, match="X has 1 features, but SymbolicRegressor was fitted with 2 features"):
        model.predict(X[:, 0])
    with pytest.raises(ValueError, match="X has 3 features, but SymbolicRegressor was fitted with 2 features"):
        model.predict(np.zeros((5, 3)))
    x = np.linspace(-1, 1, 10)
    model1 = SymbolicRegressor(population_size=20, generations=2, seed=0).fit(x, x)
    with pytest.raises(ValueError, match="X has 2 features, but SymbolicRegressor was fitted with 1 features"):
        model1.predict(np.zeros((5, 2)))


def test_fit_rejects_3d_input():
    with pytest.raises(ValueError, match=re.escape("X must have shape (n,) or (n, k)")):
        SymbolicRegressor(population_size=10, generations=1).fit(np.zeros((5, 2, 1)), np.zeros(5))


def test_fit_with_two_columns_is_valid():
    model = SymbolicRegressor(population_size=10, generations=1, seed=0).fit(np.zeros((5, 2)), np.zeros(5))
    assert model.n_features_in_ == 2


def test_multivariate_reproducible():
    X, y = product_data()
    a = SymbolicRegressor(population_size=30, generations=4, seed=5).fit(X, y)
    b = SymbolicRegressor(population_size=30, generations=4, seed=5).fit(X, y)
    assert a.expression_ == b.expression_
    np.testing.assert_array_equal(a.history_, b.history_)


# ---------------------------------------------------------------- convergence (DESIGN §18)


def test_product_target():
    X, y = product_data()
    model = SymbolicRegressor(population_size=200, generations=30, max_depth=4, seed=0).fit(X, y)
    assert np.mean((model.predict(X) - y) ** 2) < 0.1 * np.var(y)


def test_sine_target_needs_sin():
    x = np.linspace(-3, 3, 40)
    y = np.sin(x) + x
    with_sin = SymbolicRegressor(population_size=200, generations=30, max_depth=4, seed=0,
                                 function_set=("+", "-", "*", "/", "sin", "cos")).fit(x, y)
    assert np.mean((with_sin.predict(x) - y) ** 2) < 1e-6
    without = SymbolicRegressor(population_size=200, generations=30, max_depth=4, seed=0).fit(x, y)
    assert np.mean((without.predict(x) - y) ** 2) > 0.1
