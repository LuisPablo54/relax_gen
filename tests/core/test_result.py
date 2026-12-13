import numpy as np
import pytest

from benchmarks import sphere
from relaxgen import DifferentialEvolution, OptimizeResult
from relaxgen.core import OptimizeResult as CoreOptimizeResult


def _run(**kw):
    return DifferentialEvolution(population_size=6, generations=3, seed=0).minimize(sphere, [(-1, 1)] * 2, **kw)


def test_reexported_from_core():
    assert OptimizeResult is CoreOptimizeResult


def test_fields_and_types():
    res = _run()
    assert isinstance(res, OptimizeResult)
    assert isinstance(res.x, np.ndarray) and res.x.dtype == np.float64 and res.x.shape == (2,)
    assert isinstance(res.fun, float)
    assert isinstance(res.nfev, int)
    assert res.nit == 3
    assert isinstance(res.history, np.ndarray) and res.history.dtype == np.float64
    assert res.history.shape == (4,)
    assert res.success is True
    assert res.message == "Maximum number of generations reached."
    assert res.algorithm == "DifferentialEvolution"


def test_repr_contains_main_fields():
    text = repr(_run())
    for token in ("fun", "x", "nfev", "DifferentialEvolution"):
        assert token in text
    assert "\n" in text


def test_manual_construction():
    res = OptimizeResult(
        x=np.zeros(2), fun=0.0, nfev=10, nit=1, history=np.array([1.0, 0.0]),
        success=True, message="ok", algorithm="Custom",
    )
    assert res.fun == 0.0 and res.algorithm == "Custom"
    assert "Custom" in repr(res)


@pytest.mark.parametrize("maximize, expected", [(False, np.inf), (True, -np.inf)])
def test_no_finite_value_found(maximize, expected):
    opt = DifferentialEvolution(population_size=5, generations=2, seed=0)
    run = opt.maximize if maximize else opt.minimize
    res = run(lambda x: np.nan, [(-1, 1)] * 2)
    assert res.fun == expected
    assert res.success is False
    assert res.message == "No finite objective value was found."
    assert res.x.shape == (2,)
    assert len(res.history) == 3


def test_x_is_independent_copy():
    opt = DifferentialEvolution(population_size=6, generations=3, seed=0)
    res1 = opt.minimize(sphere, [(-1, 1)] * 2)
    res1.x[:] = 123.0
    res2 = opt.minimize(sphere, [(-1, 1)] * 2)
    assert np.all(np.abs(res2.x) <= 1)
