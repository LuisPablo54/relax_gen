import re
from pathlib import Path

import numpy as np
import pytest

import relaxgen
import relaxgen.algorithms
import relaxgen.core
from benchmarks import sphere
from relaxgen import maximize, minimize


def g_line(x):
    return 1.0 - x[0] - x[1]


def test_version():
    assert relaxgen.__version__ == "1.1.0"


def test_new_core_exports():
    for name in ("GenerationState", "RegressionState", "deb_fitness", "best_index", "better_or_equal",
                 "apply_boundary", "normalize_integrality", "normalize_constraints"):
        assert hasattr(relaxgen.core, name), name


def test_new_algorithms_exports():
    for name in ("UNARY_OPERATORS", "protected_exp", "protected_log", "protected_sqrt"):
        assert hasattr(relaxgen.algorithms, name), name


def test_all_unchanged():
    assert "GenerationState" not in relaxgen.__all__
    assert len(relaxgen.__all__) == 11


@pytest.mark.parametrize("shortcut", [minimize, maximize])
def test_shortcut_forwards_problem_parameters(shortcut):
    states = []
    res = shortcut(lambda x: -sphere(x) if shortcut is maximize else sphere(x), [(-2, 2)] * 3, method="de", seed=0,
                   constraints=g_line, eq_constraints=[lambda x: x[2]], eq_tol=1e-2,
                   integrality=[False, False, True], callback=states.append,
                   population_size=10, generations=8)
    assert len(states) == res.nit + 1
    assert res.x[2] == 0.0
    assert res.violation_history.shape == (res.nit + 1,)


@pytest.mark.parametrize("method, options", [
    ("de", {"strategy": "best/1/bin", "boundary": "reflect", "max_nfev": 50}),
    ("eda", {"model": "multivariate", "covariance_scale": 2.0, "boundary": "random", "target": 1e-3}),
    ("ga", {"crossover": "uniform", "mutation": "bit_flip", "patience": 3, "tol": 1e9}),
    ("qga", {"patience": 2, "tol": 1e9}),
])
def test_shortcut_forwards_constructor_options(method, options):
    res = minimize(sphere, [(-2, 2)] * 2, method=method, seed=0, population_size=10, generations=20, **options)
    direct = relaxgen.api.METHODS[method](seed=0, population_size=10, generations=20, **options).minimize(
        sphere, [(-2, 2)] * 2
    )
    np.testing.assert_array_equal(res.history, direct.history)
    assert res.status == direct.status != "max_generations"


def test_validation_order_method_options_problem():
    with pytest.raises(ValueError, match="Valid methods"):
        minimize(sphere, [(-1, 1)], method="xyz", population_size=3, constraints=5)
    with pytest.raises(ValueError):
        minimize(sphere, [(-1, 1)], method="de", population_size=3, constraints=5)
    with pytest.raises(TypeError, match="callback must be callable"):
        minimize(sphere, [(-1, 1)], method="de", population_size=5, callback=1)


def test_problem_validation_order():
    opt = relaxgen.DifferentialEvolution(population_size=5, generations=1)
    with pytest.raises(TypeError, match="func must be callable"):
        opt.minimize(None, [], constraints=5)
    with pytest.raises(ValueError, match="bounds"):
        opt.minimize(sphere, [], constraints=5)
    with pytest.raises(TypeError, match=re.escape("constraints must be a callable or a sequence of callables")):
        opt.minimize(sphere, [(0, 1)], constraints=5, eq_constraints=5)
    with pytest.raises(TypeError, match=re.escape("eq_constraints must be a callable or a sequence of callables")):
        opt.minimize(sphere, [(0, 1)], eq_constraints=5, eq_tol=-1)
    with pytest.raises(ValueError, match="eq_tol"):
        opt.minimize(sphere, [(0, 1)], eq_tol=-1, integrality=[1, 1])
    with pytest.raises(ValueError, match="integrality"):
        opt.minimize(sphere, [(0, 1)], integrality=[1, 1], callback=1)


def test_problem_parameters_are_keyword_only():
    opt = relaxgen.DifferentialEvolution(population_size=5, generations=1)
    with pytest.raises(TypeError):
        opt.minimize(sphere, [(0, 1)], False, g_line)


def test_maximize_with_constraints_converges():
    res = maximize(lambda x: x[0] + x[1], [(-2, 2)] * 2, seed=0, constraints=lambda x: x[0] ** 2 + x[1] ** 2 - 1,
                   population_size=30, generations=100)
    assert res.feasible
    assert abs(res.fun - np.sqrt(2)) < 1e-2


def _readme_new_section_blocks(repo_root):
    text = (repo_root / "README.md").read_text(encoding="utf-8")
    match = re.search(r"^##[^\n]*What's new in 1\.1[^\n]*\n(.*?)(?=^## |\Z)", text, flags=re.S | re.M)
    assert match, "README must have a 'What's new in 1.1' section"
    return re.findall(r"```python\n(.*?)```", match.group(1), flags=re.S)


def test_readme_whats_new_examples_run(repo_root, capsys):
    blocks = _readme_new_section_blocks(repo_root)
    assert len(blocks) >= 6
    namespace = {}
    for block in blocks:
        exec(compile(block, "README.md", "exec"), namespace)
    capsys.readouterr()
