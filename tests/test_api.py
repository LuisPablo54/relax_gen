import logging

import numpy as np
import pytest

import relaxgen
from benchmarks import sphere, sphere_vectorized
from relaxgen import (
    EDA,
    BaseOptimizer,
    DifferentialEvolution,
    GeneticAlgorithm,
    QuantumGeneticAlgorithm,
    maximize,
    minimize,
)
from relaxgen.api import METHODS

METHOD_NAMES = ["de", "eda", "ga", "qga"]

SMALL = {
    "de": {"population_size": 6, "generations": 4},
    "eda": {"population_size": 6, "generations": 4},
    "ga": {"population_size": 6, "generations": 4, "bits_per_variable": 10},
    "qga": {"population_size": 5, "generations": 4, "bits_per_variable": 10},
}

MIN_SIZE = {
    "de": {"population_size": 4},
    "eda": {"population_size": 4},
    "ga": {"population_size": 2, "tournament_size": 2},
    "qga": {"population_size": 1},
}


def expected_nfev(method, options):
    n, g = options["population_size"], options["generations"]
    if method == "ga":
        return n + g * (n - options.get("elitism", 1))
    if method == "eda":
        return n + g * (n - 1)
    return n * (g + 1)


BOUNDS3 = [(-1.0, 2.0), (0.5, 5.0), (-3.0, -1.0)]
LOW, HIGH = np.array(BOUNDS3).T


def run(method, func=sphere, bounds=BOUNDS3, *, maximize_=False, seed=0, **overrides):
    options = {**SMALL[method], **overrides}
    shortcut = maximize if maximize_ else minimize
    return shortcut(func, bounds, method=method, seed=seed, **options)


# ---------------------------------------------------------------- METHODS / shortcuts


def test_methods_mapping():
    assert METHODS == {
        "de": DifferentialEvolution,
        "eda": EDA,
        "ga": GeneticAlgorithm,
        "qga": QuantumGeneticAlgorithm,
    }
    for cls in METHODS.values():
        assert issubclass(cls, BaseOptimizer)


def test_public_api():
    assert relaxgen.__version__ == "1.1.0"
    assert set(relaxgen.__all__) == {
        "__version__", "OptimizeResult", "BaseOptimizer",
        "GeneticAlgorithm", "QuantumGeneticAlgorithm", "DifferentialEvolution", "EDA", "SymbolicRegressor",
        "minimize", "maximize", "curve_fit_objective",
    }
    for name in relaxgen.__all__:
        assert hasattr(relaxgen, name)
    assert any(isinstance(h, logging.NullHandler) for h in logging.getLogger("relaxgen").handlers)


def test_default_method_is_de():
    res = minimize(sphere, [(-1, 1)] * 2, seed=0, population_size=6, generations=2)
    assert res.algorithm == "DifferentialEvolution"


def test_method_is_case_insensitive():
    a = minimize(sphere, [(-1, 1)] * 2, method="DE", seed=0, population_size=6, generations=2)
    b = minimize(sphere, [(-1, 1)] * 2, method="de", seed=0, population_size=6, generations=2)
    np.testing.assert_array_equal(a.x, b.x)


@pytest.mark.parametrize("method", METHOD_NAMES)
def test_shortcuts_match_classes(method):
    options = SMALL[method]
    for shortcut, name in ((minimize, "minimize"), (maximize, "maximize")):
        res_short = shortcut(sphere, BOUNDS3, method=method, seed=3, **options)
        res_cls = getattr(METHODS[method](seed=3, **options), name)(sphere, BOUNDS3)
        np.testing.assert_array_equal(res_short.x, res_cls.x)
        np.testing.assert_array_equal(res_short.history, res_cls.history)
        assert res_short.fun == res_cls.fun
        assert res_short.algorithm == METHODS[method].__name__


def test_shortcut_passes_vectorized():
    res = minimize(sphere_vectorized, [(-1, 1)] * 2, seed=0, vectorized=True, population_size=6, generations=2)
    assert res.fun == sphere(res.x)


def test_unknown_method():
    with pytest.raises(ValueError, match="Valid methods") as info:
        minimize(sphere, [(-1, 1)], method="xyz")
    assert "Unknown method 'xyz'" in str(info.value)
    with pytest.raises(ValueError, match="Valid methods"):
        maximize(sphere, [(-1, 1)], method="nelder-mead")


def test_method_validated_before_options():
    with pytest.raises(ValueError, match="Valid methods"):
        minimize(sphere, [(-1, 1)], method="xyz", population_sizee=5)


@pytest.mark.parametrize("method", [None, 1, DifferentialEvolution])
def test_method_must_be_string(method):
    with pytest.raises(TypeError):
        minimize(sphere, [(-1, 1)], method=method)


def test_unknown_option():
    with pytest.raises(TypeError):
        minimize(sphere, [(-1, 1)], population_sizee=5)
    with pytest.raises(TypeError):
        maximize(sphere, [(-1, 1)], method="ga", mutation=0.5)


def test_invalid_option_value():
    with pytest.raises(ValueError):
        minimize(sphere, [(-1, 1)], method="de", population_size=3)


def test_func_not_callable():
    with pytest.raises(TypeError, match="func must be callable"):
        minimize(None, [(-1, 1)])


# ---------------------------------------------------------------- generic properties


@pytest.mark.parametrize("method", METHOD_NAMES)
@pytest.mark.parametrize("maximize_", [False, True], ids=["min", "max"])
def test_result_basic_properties(method, maximize_):
    res = run(method, maximize_=maximize_)
    g = SMALL[method]["generations"]
    assert res.x.shape == (3,)
    assert res.x.dtype == np.float64
    assert np.all(res.x >= LOW) and np.all(res.x <= HIGH)
    assert len(res.history) == g + 1
    assert res.nit == g
    diffs = np.diff(res.history)
    assert np.all(diffs >= 0) if maximize_ else np.all(diffs <= 0)
    assert res.history[-1] == res.fun
    assert res.fun == sphere(res.x)
    assert res.nfev == expected_nfev(method, SMALL[method])
    assert res.success is True
    assert res.algorithm == METHODS[method].__name__


@pytest.mark.parametrize("method", METHOD_NAMES)
def test_reproducible_same_instance_and_new_instance(method):
    opt = METHODS[method](seed=11, **SMALL[method])
    r1 = opt.minimize(sphere, BOUNDS3)
    r2 = opt.minimize(sphere, BOUNDS3)
    r3 = METHODS[method](seed=11, **SMALL[method]).minimize(sphere, BOUNDS3)
    for other in (r2, r3):
        np.testing.assert_array_equal(r1.x, other.x)
        np.testing.assert_array_equal(r1.history, other.history)
        assert r1.fun == other.fun
        assert r1.nfev == other.nfev


@pytest.mark.parametrize("method", METHOD_NAMES)
def test_different_seeds_differ(method):
    r1 = run(method, seed=1)
    r2 = run(method, seed=2)
    assert not np.array_equal(r1.history, r2.history)


@pytest.mark.parametrize("method", METHOD_NAMES)
def test_initial_population_independent_of_generations(method):
    r1 = run(method, seed=5, generations=1)
    r2 = run(method, seed=5, generations=4)
    assert r1.history[0] == r2.history[0]


@pytest.mark.parametrize("method", METHOD_NAMES)
def test_maximize_equals_negated_minimize(method):
    def f(x):
        return float(-np.sum((x - 0.7) ** 2) + x[0])

    r_max = run(method, f, maximize_=True, seed=4)
    r_min = run(method, lambda x: -f(x), seed=4)
    assert r_max.fun == -r_min.fun
    np.testing.assert_array_equal(r_max.x, r_min.x)
    np.testing.assert_array_equal(r_max.history, -r_min.history)


@pytest.mark.parametrize("method", METHOD_NAMES)
@pytest.mark.parametrize("maximize_", [False, True], ids=["min", "max"])
def test_vectorized_matches_per_individual(method, maximize_):
    r_ind = run(method, sphere, maximize_=maximize_, seed=8)
    r_vec = run(method, sphere_vectorized, maximize_=maximize_, seed=8, vectorized=True)
    np.testing.assert_allclose(r_vec.x, r_ind.x)
    np.testing.assert_allclose(r_vec.fun, r_ind.fun)
    assert r_vec.nfev == r_ind.nfev


@pytest.mark.parametrize("method", METHOD_NAMES)
def test_nan_region_never_chosen(method):
    def f(x):
        return np.nan if x[0] > 0 else sphere(x)

    res = run(method, f, [(-1, 1)] * 2, seed=3, population_size=10, generations=5)
    assert np.isfinite(res.fun)
    assert res.x[0] <= 0
    assert res.fun == f(res.x)
    assert np.all(np.isfinite(res.history))


@pytest.mark.parametrize("method", METHOD_NAMES)
def test_plus_inf_is_worst_when_maximizing(method):
    def f(x):
        return np.inf if x[0] > 0 else -sphere(x)

    res = run(method, f, [(-1, 1)] * 2, maximize_=True, seed=3, population_size=10, generations=5)
    assert np.isfinite(res.fun)
    assert res.x[0] <= 0


@pytest.mark.parametrize("method", METHOD_NAMES)
def test_silent_by_default(method, capsys, caplog):
    caplog.set_level(logging.DEBUG, logger="relaxgen")
    run(method)
    run(method, maximize_=True)
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""
    assert [r for r in caplog.records if r.name.startswith("relaxgen")] == []


@pytest.mark.parametrize("method", METHOD_NAMES)
def test_func_receives_1d_copy(method):
    shapes = set()

    def f(x):
        shapes.add((type(x), x.shape))
        value = sphere(x)
        x[:] = 1e6
        return value

    res = run(method, f)
    assert shapes == {(np.ndarray, (3,))}
    assert np.all(res.x >= LOW) and np.all(res.x <= HIGH)
    assert res.fun == sphere(res.x)


# ---------------------------------------------------------------- edge cases


@pytest.mark.parametrize("method", METHOD_NAMES)
def test_single_variable(method):
    def f(x):
        assert x.shape == (1,)
        return float((x[0] - 0.3) ** 2)

    res = run(method, f, [(-1, 1)])
    assert res.x.shape == (1,)
    assert -1 <= res.x[0] <= 1
    assert res.fun == f(res.x)


@pytest.mark.parametrize("method", METHOD_NAMES)
def test_minimum_population_size(method):
    options = {**SMALL[method], **MIN_SIZE[method]}
    res = run(method, **MIN_SIZE[method])
    assert res.nfev == expected_nfev(method, options)
    assert len(res.history) == options["generations"] + 1


@pytest.mark.parametrize("method", METHOD_NAMES)
def test_single_generation(method):
    res = run(method, generations=1)
    assert len(res.history) == 2
    assert res.nit == 1
    assert res.nfev == expected_nfev(method, {**SMALL[method], "generations": 1})


@pytest.mark.parametrize("method", METHOD_NAMES)
def test_generations_zero_rejected(method):
    with pytest.raises(ValueError):
        METHODS[method](generations=0)


@pytest.mark.parametrize("method", METHOD_NAMES)
@pytest.mark.parametrize("ret", [None, np.array([1.0, 2.0]), 1j])
def test_non_scalar_return(method, ret):
    with pytest.raises(TypeError, match="real scalar"):
        run(method, lambda x: ret)


@pytest.mark.parametrize("method", METHOD_NAMES)
def test_vectorized_wrong_shape(method):
    with pytest.raises(ValueError, match="vectorized objective"):
        run(method, lambda X: np.sum(X, axis=1, keepdims=True), vectorized=True)


@pytest.mark.parametrize("method", METHOD_NAMES)
@pytest.mark.parametrize("bounds", [[], (0, 1), [(1, 0)], [(0, np.nan)]])
def test_invalid_bounds(method, bounds):
    with pytest.raises(ValueError, match="bound"):
        run(method, bounds=bounds)


@pytest.mark.parametrize("method", METHOD_NAMES)
def test_hyperparameters_are_keyword_only(method):
    with pytest.raises(TypeError):
        METHODS[method](10)


@pytest.mark.parametrize("method", METHOD_NAMES)
def test_exception_in_func_propagates(method):
    def f(x):
        raise RuntimeError("user error")

    with pytest.raises(RuntimeError, match="user error"):
        run(method, f)
