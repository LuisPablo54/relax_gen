import re

import numpy as np
import pytest

import relaxgen
from benchmarks import sphere
from relaxgen import OptimizeResult
from relaxgen.api import METHODS
from relaxgen.core import Objective, normalize_constraints

CONSTRAINT_MSG = re.escape("constraint function must return real values")
VEC_CONSTRAINT_MSG = re.escape("vectorized constraint must return an array of shape (n,) or (n, m), got shape")
METHOD_NAMES = sorted(METHODS)

SMALL = {
    "de": {"population_size": 10, "generations": 15},
    "eda": {"population_size": 10, "generations": 15},
    "ga": {"population_size": 10, "generations": 15, "bits_per_variable": 12},
    "qga": {"population_size": 8, "generations": 15, "bits_per_variable": 12},
}


def g_line(x):
    return 1.0 - x[0] - x[1]


def g_line_vec(X):
    return 1.0 - X[:, 0] - X[:, 1]


def make(method, **kw):
    return METHODS[method](seed=0, **{**SMALL[method], **kw})


# ---------------------------------------------------------------- normalize_constraints


def test_normalize_constraints():
    assert normalize_constraints(None, "constraints") == ()
    assert normalize_constraints(g_line, "constraints") == (g_line,)
    assert normalize_constraints([g_line, sphere], "constraints") == (g_line, sphere)
    assert normalize_constraints((g_line,), "constraints") == (g_line,)
    assert normalize_constraints([], "constraints") == ()


@pytest.mark.parametrize("bad", [1, "g", [g_line, 2], {"g": g_line}])
def test_normalize_constraints_type_error(bad):
    with pytest.raises(TypeError, match=re.escape("eq_constraints must be a callable or a sequence of callables")):
        normalize_constraints(bad, "eq_constraints")


# ---------------------------------------------------------------- Objective.evaluate


def test_evaluate_without_constraints():
    obj = Objective(sphere)
    assert obj.has_constraints is False
    F, V = obj.evaluate(np.array([[1.0, 2.0], [0.0, 0.0]]))
    assert V is None
    np.testing.assert_array_equal(F, [5.0, 0.0])
    np.testing.assert_array_equal(obj(np.array([[1.0, 2.0]])), [5.0])


def test_violation_inequalities_and_equalities():
    obj = Objective(
        sphere,
        constraints=(g_line, lambda x: np.array([x[0] - 2.0, -x[1]])),
        eq_constraints=(lambda x: x[0] - x[1],),
        eq_tol=0.1,
    )
    assert obj.has_constraints is True
    X = np.array([[0.5, 0.5], [3.0, -1.0], [0.0, 0.0]])
    F, V = obj.evaluate(X)
    np.testing.assert_array_equal(F, [0.5, 10.0, 0.0])
    # row 0: feasible; row 1: g_line ok (-1), x0-2=1, -x1=1, |h|=4 -> 3.9; row 2: g_line=1, |h|=0
    np.testing.assert_allclose(V, [0.0, 1.0 + 1.0 + 3.9, 1.0])
    assert V.dtype == np.float64
    assert obj.nfev == 3


def test_violation_independent_of_direction():
    X = np.array([[0.0, 0.0], [1.0, 1.0]])
    _, V_min = Objective(sphere, constraints=(g_line,)).evaluate(X)
    _, V_max = Objective(sphere, constraints=(g_line,), maximize=True).evaluate(X)
    np.testing.assert_array_equal(V_min, V_max)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_constraint_gives_infinite_violation(bad):
    _, V = Objective(sphere, constraints=(lambda x: bad if x[0] > 0 else -1.0,)).evaluate(
        np.array([[1.0, 0.0], [-1.0, 0.0]])
    )
    np.testing.assert_array_equal(V, [np.inf, 0.0])


def test_constraint_evaluations_not_counted_and_receive_copies():
    def g(x):
        x[:] = 99.0
        return -1.0

    obj = Objective(sphere, constraints=(g, g))
    X = np.ones((4, 2))
    obj.evaluate(X)
    assert obj.nfev == 4
    np.testing.assert_array_equal(X, 1.0)


@pytest.mark.parametrize("ret", [None, 1j, "abc"])
def test_per_individual_constraint_type_error(ret):
    with pytest.raises(TypeError, match=CONSTRAINT_MSG):
        Objective(sphere, constraints=(lambda x: ret,)).evaluate(np.zeros((2, 2)))


def test_vectorized_constraints_shapes():
    obj = Objective(
        lambda X: np.sum(X**2, axis=1), vectorized=True,
        constraints=(g_line_vec, lambda X: np.column_stack([X[:, 0] - 2.0, -X[:, 1]])),
    )
    _, V = obj.evaluate(np.array([[0.5, 0.5], [3.0, -1.0]]))
    np.testing.assert_allclose(V, [0.0, 2.0])


@pytest.mark.parametrize("ret", [lambda X: np.zeros((len(X), 1, 1)), lambda X: np.zeros(len(X) + 1), lambda X: 0.0])
def test_vectorized_constraint_wrong_shape(ret):
    obj = Objective(lambda X: np.sum(X, axis=1), vectorized=True, constraints=(ret,))
    with pytest.raises(ValueError, match=VEC_CONSTRAINT_MSG):
        obj.evaluate(np.zeros((3, 2)))


# ---------------------------------------------------------------- problem validation


@pytest.mark.parametrize("kwargs, exc", [
    ({"constraints": 5}, TypeError),
    ({"eq_constraints": "h"}, TypeError),
    ({"eq_tol": -1e-3}, ValueError),
    ({"eq_tol": np.inf}, ValueError),
    ({"eq_tol": "small"}, TypeError),
])
def test_problem_validation(kwargs, exc):
    with pytest.raises(exc):
        make("de").minimize(sphere, [(-1, 1)] * 2, **kwargs)


# ---------------------------------------------------------------- result fields


def test_result_defaults_for_manual_construction():
    res = OptimizeResult(x=np.zeros(1), fun=0.0, nfev=1, nit=0, history=np.zeros(1), success=True,
                         message="ok", algorithm="X")
    assert res.status == "max_generations"
    assert res.constraint_violation == 0.0
    assert res.feasible is True
    assert res.violation_history is None


@pytest.mark.parametrize("method", METHOD_NAMES)
def test_unconstrained_result_fields(method):
    res = make(method).minimize(sphere, [(-1, 1)] * 2)
    assert res.feasible is True and res.constraint_violation == 0.0
    np.testing.assert_array_equal(res.violation_history, np.zeros(res.nit + 1))
    text = repr(res)
    for token in ("status", "constraint_violation", "feasible"):
        assert token in text


@pytest.mark.parametrize("method", METHOD_NAMES)
@pytest.mark.parametrize("maximize", [False, True], ids=["min", "max"])
def test_constrained_run_properties(method, maximize):
    opt = make(method)
    if maximize:
        res = opt.maximize(lambda x: -sphere(x), [(-2, 2)] * 2, constraints=g_line)
        internal = -res.history
    else:
        res = opt.minimize(sphere, [(-2, 2)] * 2, constraints=g_line)
        internal = res.history
    vh = res.violation_history
    assert vh.shape == (res.nit + 1,)
    assert np.all(np.diff(vh) <= 0)
    for k in range(1, len(vh)):
        assert vh[k] < vh[k - 1] or (vh[k] == vh[k - 1] and internal[k] <= internal[k - 1])
    assert res.constraint_violation == vh[-1]
    assert res.feasible == (res.constraint_violation == 0)
    assert np.all(res.x >= -2) and np.all(res.x <= 2)
    sign = -1 if maximize else 1
    assert res.fun == sign * sphere(res.x)
    assert res.constraint_violation == max(0.0, g_line(res.x))


@pytest.mark.parametrize("method", METHOD_NAMES)
def test_vectorized_matches_per_individual(method):
    r_ind = make(method).minimize(sphere, [(-2, 2)] * 2, constraints=g_line)
    r_vec = make(method).minimize(lambda X: np.sum(X**2, axis=1), [(-2, 2)] * 2, constraints=g_line_vec,
                                  vectorized=True)
    np.testing.assert_allclose(r_vec.x, r_ind.x)
    np.testing.assert_allclose(r_vec.fun, r_ind.fun)
    np.testing.assert_allclose(r_vec.violation_history, r_ind.violation_history)


@pytest.mark.parametrize("method", METHOD_NAMES)
@pytest.mark.parametrize("maximize", [False, True], ids=["min", "max"])
def test_fully_infeasible(method, maximize):
    opt = make(method)
    run = opt.maximize if maximize else opt.minimize
    res = run(sphere, [(-1, 1)] * 2, constraints=lambda x: 1.5 + x[0])
    assert res.feasible is False
    assert res.success is False
    assert res.message == "No feasible solution was found."
    assert res.constraint_violation > 0
    # Deb: among infeasible points the smallest violation wins -> x0 close to the lower bound
    assert res.x[0] < -0.5


@pytest.mark.parametrize("method", METHOD_NAMES)
def test_nan_constraint_region_avoided(method):
    res = make(method).minimize(sphere, [(-2, 2)] * 2, constraints=lambda x: np.nan if x[0] < 0 else -1.0)
    assert res.feasible and res.x[0] >= 0


@pytest.mark.parametrize("method", METHOD_NAMES)
def test_target_requires_feasibility(method):
    res = make(method, target=100.0).minimize(sphere, [(-2, 2)] * 2, constraints=g_line)
    assert res.feasible or res.status != "target"


def test_callback_reports_violation():
    states = []
    res = make("de").minimize(sphere, [(-2, 2)] * 2, constraints=g_line, callback=states.append)
    for s in states:
        assert s.feasible == (s.constraint_violation == 0)
        assert np.all(s.population_violation >= 0)
    assert states[-1].constraint_violation == res.constraint_violation


def test_shortcut_with_constraints():
    res = relaxgen.minimize(sphere, [(-2, 2)] * 2, method="de", seed=0, constraints=[g_line],
                            population_size=30, generations=100)
    assert res.feasible and abs(res.fun - 0.5) < 1e-3


# ---------------------------------------------------------------- convergence (DESIGN §18)


def g06(x):
    return (x[0] - 10) ** 3 + (x[1] - 20) ** 3


G06_CONSTRAINTS = [
    lambda x: -((x[0] - 5) ** 2) - (x[1] - 5) ** 2 + 100,
    lambda x: (x[0] - 6) ** 2 + (x[1] - 5) ** 2 - 82.81,
]


def test_g06_de():
    res = METHODS["de"](population_size=50, generations=300, seed=0).minimize(
        g06, [(13, 100), (0, 100)], constraints=G06_CONSTRAINTS
    )
    assert res.feasible and res.success
    assert abs(res.fun + 6961.81388) < 0.1


@pytest.mark.parametrize("method, options, check", [
    ("ga", {"population_size": 60, "generations": 150}, lambda f: f < 0.55),
    ("de", {"population_size": 30, "generations": 100}, lambda f: abs(f - 0.5) < 1e-3),
    ("eda", {"population_size": 50, "generations": 100}, lambda f: f < 0.55),
])
def test_linear_inequality(method, options, check):
    res = METHODS[method](seed=0, **options).minimize(sphere, [(-2, 2)] * 2, constraints=g_line)
    assert res.feasible
    assert check(res.fun)


def test_linear_equality_de():
    res = METHODS["de"](population_size=30, generations=150, seed=0).minimize(
        sphere, [(-2, 2)] * 2, eq_constraints=lambda x: x[0] + x[1] - 1, eq_tol=1e-4
    )
    assert res.feasible
    assert abs(res.fun - 0.5) < 1e-3
    assert abs(res.x[0] + res.x[1] - 1) <= 1e-4
