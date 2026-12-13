import numpy as np
import pytest

from benchmarks import sphere
from relaxgen import EDA, DifferentialEvolution, GeneticAlgorithm, QuantumGeneticAlgorithm, SymbolicRegressor
from relaxgen.api import METHODS

SMALL = {
    "de": {"population_size": 6, "generations": 30},
    "eda": {"population_size": 6, "generations": 30},
    "ga": {"population_size": 6, "generations": 30, "bits_per_variable": 10},
    "qga": {"population_size": 5, "generations": 30, "bits_per_variable": 10},
}
BOUNDS = [(-3.0, 3.0)] * 2


def evals_per_generation(method, options):
    n = options["population_size"]
    return {"ga": n - options.get("elitism", 1), "eda": n - 1}.get(method, n)


def nfev_after(method, options, nit):
    return options["population_size"] + nit * evals_per_generation(method, options)


def make(method, **kw):
    return METHODS[method](seed=0, **{**SMALL[method], **kw})


@pytest.mark.parametrize("method", sorted(METHODS))
def test_default_status(method):
    res = make(method).minimize(sphere, BOUNDS)
    assert res.status == "max_generations"
    assert res.nit == 30
    assert res.message == "Maximum number of generations reached."


@pytest.mark.parametrize("method", sorted(METHODS))
def test_max_nfev(method):
    max_nfev = 37
    res = make(method, max_nfev=max_nfev).minimize(sphere, BOUNDS)
    epg = evals_per_generation(method, SMALL[method])
    assert res.status == "max_nfev"
    assert res.message == "Maximum number of function evaluations reached."
    assert res.nfev <= max_nfev
    assert res.nfev + epg > max_nfev
    assert res.nfev == nfev_after(method, SMALL[method], res.nit)
    assert res.nit < 30
    assert len(res.history) == res.nit + 1
    assert res.violation_history.shape == (res.nit + 1,)


def test_max_nfev_not_reported_on_last_generation():
    res = DifferentialEvolution(population_size=10, generations=4, max_nfev=50, seed=0).minimize(sphere, BOUNDS)
    assert res.status == "max_generations"
    assert res.nfev == 50 and res.nit == 4


@pytest.mark.parametrize("method", sorted(METHODS))
def test_target_minimize(method):
    res = make(method, target=1.0).minimize(sphere, BOUNDS)
    assert res.status == "target"
    assert res.message == "Target objective value reached."
    assert res.fun <= 1.0
    assert res.nit < 30
    assert np.all(res.history[:-1] > 1.0)
    assert len(res.history) == res.nit + 1


@pytest.mark.parametrize("method", sorted(METHODS))
def test_target_maximize_uses_greater_equal(method):
    res = make(method, target=-1.0).maximize(lambda x: -sphere(x), BOUNDS)
    assert res.status == "target"
    assert res.fun >= -1.0
    assert np.all(res.history[:-1] < -1.0)


@pytest.mark.parametrize("method", sorted(METHODS))
def test_target_reached_by_initial_population(method):
    res = make(method, target=1e9).minimize(sphere, BOUNDS)
    assert res.status == "target"
    assert res.nit == 0
    assert len(res.history) == 1
    assert res.nfev == SMALL[method]["population_size"]


@pytest.mark.parametrize("method", sorted(METHODS))
def test_patience_constant_function(method):
    res = make(method, patience=4).minimize(lambda x: 1.0, BOUNDS)
    assert res.status == "stagnation"
    assert res.message == "No improvement greater than tol in the last 4 generations."
    assert res.nit == 4
    assert len(res.history) == 5


@pytest.mark.parametrize("method", sorted(METHODS))
def test_patience_with_large_tol(method):
    res = make(method, patience=3, tol=1e12).minimize(sphere, BOUNDS)
    assert res.status == "stagnation"
    assert res.nit == 3


def test_patience_zero_tol_keeps_running_while_improving():
    res = DifferentialEvolution(population_size=20, generations=15, patience=15, seed=0).minimize(sphere, BOUNDS)
    assert res.status == "max_generations"


@pytest.mark.parametrize("method", sorted(METHODS))
@pytest.mark.parametrize("criterion", [{"max_nfev": 40}, {"target": 0.5}, {"patience": 2, "tol": 0.5}])
def test_stopped_run_is_prefix_of_full_run(method, criterion):
    states = []
    full = make(method).minimize(sphere, BOUNDS, callback=lambda s: states.append(s))
    stopped = make(method, **criterion).minimize(sphere, BOUNDS)
    assert stopped.nit < full.nit
    np.testing.assert_array_equal(stopped.history, full.history[: stopped.nit + 1])
    np.testing.assert_array_equal(stopped.x, states[stopped.nit].x)
    assert stopped.fun == states[stopped.nit].fun
    assert stopped.nfev == states[stopped.nit].nfev


@pytest.mark.parametrize("cls", [GeneticAlgorithm, QuantumGeneticAlgorithm, DifferentialEvolution, EDA])
def test_criteria_validation(cls):
    with pytest.raises(ValueError):
        cls(population_size=10, max_nfev=9)
    cls(population_size=10, max_nfev=10)
    for kwargs in ({"max_nfev": 10.0}, {"max_nfev": True}, {"target": "low"}, {"target": True},
                   {"patience": 1.5}, {"tol": "0"}, {"tol": None}):
        with pytest.raises(TypeError):
            cls(**kwargs)
    for kwargs in ({"target": np.nan}, {"target": np.inf}, {"patience": 0}, {"tol": -1e-9}, {"tol": np.inf}):
        with pytest.raises(ValueError):
            cls(**kwargs)
    cls(target=-5, patience=1, tol=0)


# ---------------------------------------------------------------- SymbolicRegressor

X_LIN = np.linspace(-10, 10, 30)
Y_LIN = 2 * X_LIN + 3


def test_gp_defaults():
    model = SymbolicRegressor(population_size=20, generations=4, seed=0).fit(X_LIN, Y_LIN)
    assert model.n_generations_ == 4
    assert model.stop_reason_ == "max_generations"
    assert len(model.history_) == 5


def test_gp_target():
    model = SymbolicRegressor(population_size=20, generations=10, target=1e9, seed=0).fit(X_LIN, Y_LIN)
    assert model.stop_reason_ == "target"
    assert model.n_generations_ == 0
    assert len(model.history_) == 1


def test_gp_target_stops_when_fitness_below():
    full = SymbolicRegressor(population_size=30, generations=15, seed=0).fit(X_LIN, Y_LIN)
    target = float(full.history_[5])
    model = SymbolicRegressor(population_size=30, generations=15, target=target, seed=0).fit(X_LIN, Y_LIN)
    assert model.stop_reason_ == "target"
    assert model.fitness_ <= target
    np.testing.assert_array_equal(model.history_, full.history_[: model.n_generations_ + 1])


def test_gp_patience():
    model = SymbolicRegressor(population_size=20, generations=10, patience=2, tol=1e12, seed=0).fit(X_LIN, Y_LIN)
    assert model.stop_reason_ == "stagnation"
    assert model.n_generations_ == 2
    assert len(model.history_) == 3


def test_gp_criteria_validation():
    with pytest.raises(TypeError):
        SymbolicRegressor(max_nfev=100)
    with pytest.raises(ValueError):
        SymbolicRegressor(target=np.nan)
    with pytest.raises(ValueError):
        SymbolicRegressor(patience=0)
    with pytest.raises(ValueError):
        SymbolicRegressor(tol=-1.0)
    with pytest.raises(TypeError):
        SymbolicRegressor(target="x")
