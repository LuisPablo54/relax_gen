"""Compatibility with RelaxGEN 1.0 when the 1.1 features are not used (DESIGN §10, §18).

Exact on the golden's platform; across different CPUs/BLAS/libm, last-ulp differences are tolerated (rtol=1e-9).
Bit-for-bit equivalence between implicit defaults, explicit defaults and the class API is checked on every platform.
"""

import json
from pathlib import Path

import numpy as np
import pytest

import relaxgen
from benchmarks import HEAT_EXCHANGER_BOUNDS, ackley, bump_1d, heat_exchanger, sphere, sphere_vectorized
from relaxgen import SymbolicRegressor, curve_fit_objective

HERE = Path(__file__).parent
GOLDEN = json.loads((HERE / "data" / "golden_v1_0.json").read_text(encoding="utf-8"))
DATA = np.loadtxt(HERE / "data.csv", delimiter=",", skiprows=1)

FUNCTIONS = {
    "sphere": sphere,
    "sphere_vectorized": sphere_vectorized,
    "bump_1d": bump_1d,
    "ackley": ackley,
    "heat_exchanger": heat_exchanger,
    "polynomial_fit": curve_fit_objective("polynomial", DATA[:, 0], DATA[:, 1]),
}

_GP_X = np.linspace(-5, 5, 40)
GP_DATA = {
    "linear": (np.linspace(-10, 10, 30), 2 * np.linspace(-10, 10, 30) + 3),
    "quadratic_2d": (_GP_X.reshape(-1, 1), _GP_X**2 + 2 * _GP_X + 1 + np.random.default_rng(42).normal(0, 0.5, 40)),
}

EXPLICIT_OPTIONS = {
    "ga": {"crossover": "one_point", "mutation": "bit_flip"},
    "qga": {},
    "de": {"strategy": "rand/1/bin", "boundary": "clip"},
    "eda": {"model": "univariate", "boundary": "clip"},
}

OPT_CASES = GOLDEN["optimizers"]
GP_CASES = GOLDEN["gp"]


def test_golden_file_is_from_v1_0():
    assert GOLDEN["relaxgen_version"] == "1.0.0"
    assert len(OPT_CASES) >= 20 and len(GP_CASES) == 2
    assert HEAT_EXCHANGER_BOUNDS  # benchmark used by the golden cases


def _run(case, explicit):
    shortcut = relaxgen.minimize if case["direction"] == "minimize" else relaxgen.maximize
    options = dict(case["options"])
    problem = {}
    if explicit:
        options.update(EXPLICIT_OPTIONS[case["method"]])
        problem = {"constraints": [], "integrality": [False] * len(case["bounds"]), "callback": lambda s: None}
    return shortcut(FUNCTIONS[case["func"]], case["bounds"], method=case["method"], seed=case["seed"],
                    vectorized=case["vectorized"], **problem, **options)


RTOL, ATOL = 1e-9, 1e-12


def _assert_close(actual, expected):
    actual, expected = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL)


def _assert_same(res, golden):
    _assert_close(res.x, golden["x"])
    _assert_close(res.fun, golden["fun"])
    assert res.nfev == golden["nfev"]
    assert res.nit == golden["nit"]
    _assert_close(res.history, golden["history"])


def _run_class_api(case):
    opt = relaxgen.api.METHODS[case["method"]](seed=case["seed"], **case["options"])
    return getattr(opt, case["direction"])(FUNCTIONS[case["func"]], case["bounds"], vectorized=case["vectorized"])


def _assert_identical(a, b):
    assert np.array_equal(a.x, b.x) and a.x.shape == b.x.shape
    assert a.fun == b.fun
    assert a.nfev == b.nfev
    assert a.nit == b.nit
    assert np.array_equal(a.history, b.history) and a.history.shape == b.history.shape


@pytest.mark.parametrize("case", OPT_CASES, ids=[c["id"] for c in OPT_CASES])
def test_optimizer_defaults_match_v1_0(case):
    _assert_same(_run(case, explicit=False), case["result"])


@pytest.mark.parametrize("case", OPT_CASES, ids=[c["id"] for c in OPT_CASES])
def test_optimizer_explicit_defaults_match_v1_0(case):
    _assert_same(_run(case, explicit=True), case["result"])


@pytest.mark.parametrize("case", OPT_CASES, ids=[c["id"] for c in OPT_CASES])
def test_optimizer_class_api_matches_v1_0(case):
    res = _run_class_api(case)
    _assert_same(res, case["result"])
    assert res.status == "max_generations"
    assert res.feasible is True and res.constraint_violation == 0.0


@pytest.mark.parametrize("case", OPT_CASES, ids=[c["id"] for c in OPT_CASES])
def test_optimizer_paths_identical(case):
    base = _run(case, explicit=False)
    _assert_identical(_run(case, explicit=True), base)
    _assert_identical(_run_class_api(case), base)


def _fit(case, explicit):
    X, y = GP_DATA[case["data"]]
    kwargs = {"function_set": ("+", "-", "*", "/")} if explicit else {}
    model = SymbolicRegressor(seed=case["seed"], **case["options"], **kwargs)
    if explicit:
        return model.fit(X, y, callback=lambda s: None)
    return model.fit(X, y)


@pytest.mark.parametrize("explicit", [False, True], ids=["defaults", "explicit"])
@pytest.mark.parametrize("case", GP_CASES, ids=[c["id"] for c in GP_CASES])
def test_gp_matches_v1_0(case, explicit):
    model = _fit(case, explicit)
    golden = case["result"]
    assert model.expression_ == golden["expression"]
    _assert_close(model.fitness_, golden["fitness"])
    _assert_close(model.history_, golden["history"])


@pytest.mark.parametrize("case", GP_CASES, ids=[c["id"] for c in GP_CASES])
def test_gp_paths_identical(case):
    a, b = _fit(case, explicit=False), _fit(case, explicit=True)
    assert a.expression_ == b.expression_
    assert a.fitness_ == b.fitness_
    assert np.array_equal(a.history_, b.history_) and len(a.history_) == len(b.history_)
