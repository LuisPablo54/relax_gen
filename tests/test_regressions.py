"""Regression tests for the bugs found in 0.4.x (one section per bug, see DESIGN §8)."""

import importlib.util
import random
import shutil
import subprocess
import sys
import tomllib
import zipfile

import numpy as np
import pytest

import relaxgen
from benchmarks import bump_1d, sphere
from relaxgen import EDA, DifferentialEvolution, GeneticAlgorithm, QuantumGeneticAlgorithm, SymbolicRegressor
from relaxgen.algorithms import decode_binary, observe

# ---------------------------------------------------------------- 1. packaging


def test_find_packages_includes_subpackages(repo_root):
    setuptools = pytest.importorskip("setuptools")
    found = setuptools.find_packages(str(repo_root), include=["relaxgen*"])
    for pkg in ("relaxgen", "relaxgen.core", "relaxgen.algorithms", "relaxgen.utils"):
        assert pkg in found


def test_pyproject_version_and_dependencies(repo_root):
    with open(repo_root / "pyproject.toml", "rb") as fh:
        data = tomllib.load(fh)
    assert data["project"]["version"] == "1.1.0" == relaxgen.__version__
    assert data["project"]["dependencies"] == ["numpy>=1.24"]
    assert "packages" not in data.get("tool", {}).get("setuptools", {}) or not isinstance(
        data["tool"]["setuptools"]["packages"], list
    )


def test_legacy_package_not_a_source_package(repo_root):
    assert not (repo_root / "relax_gen" / "__init__.py").exists()


def test_legacy_directories_not_tracked(repo_root):
    try:
        proc = subprocess.run(
            ["git", "ls-files", "relax_gen", "relax_gen.egg-info"],
            cwd=repo_root, capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        pytest.skip(f"git not available: {exc}")
    if proc.returncode != 0:
        pytest.skip("repository root is not a git checkout")
    assert proc.stdout.strip() == ""


def _copy_project(repo_root, dest):
    shutil.copytree(repo_root / "relaxgen", dest / "relaxgen", ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("pyproject.toml", "README.md", "LICENSE"):
        if (repo_root / name).exists():
            shutil.copy(repo_root / name, dest / name)


EXPECTED_FILES = (
    "relaxgen/core/base.py",
    "relaxgen/algorithms/differential_evolution.py",
    "relaxgen/utils/curve_fitting.py",
)


def test_build_py_includes_all_subpackages(repo_root, tmp_path):
    pytest.importorskip("setuptools", minversion="77")
    src, out = tmp_path / "src", tmp_path / "out"
    _copy_project(repo_root, src)
    proc = subprocess.run(
        [sys.executable, "-c", "from setuptools import setup; setup()", "build_py", "--build-lib", str(out)],
        cwd=src, capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    for name in EXPECTED_FILES:
        assert (out / name).is_file(), name
    assert (out / "relaxgen" / "py.typed").is_file()
    assert not (out / "relax_gen").exists()


@pytest.mark.slow
def test_wheel_contains_all_subpackages(repo_root, tmp_path):
    pytest.importorskip("setuptools", minversion="77")
    src, out = tmp_path / "src", tmp_path / "dist"
    _copy_project(repo_root, src)
    proc = subprocess.run(
        [sys.executable, "-m", "pip", "wheel", str(src), "--no-deps", "--no-build-isolation", "-q", "-w", str(out)],
        capture_output=True, text=True, timeout=300,
    )
    if proc.returncode != 0:
        if "install_layout" in proc.stderr:
            pytest.skip("known Debian setuptools bug (install_layout) prevents building wheels here")
        pytest.fail(f"wheel build failed:\n{proc.stderr}")
    wheels = list(out.glob("*.whl"))
    assert len(wheels) == 1
    names = zipfile.ZipFile(wheels[0]).namelist()
    for name in EXPECTED_FILES:
        assert name in names
    assert "relaxgen/py.typed" in names
    assert not any(n.startswith("relax_gen/") for n in names)


# ---------------------------------------------------------------- 2. genetic programming

X_LIN = np.linspace(-10, 10, 30)
Y_LIN = 2 * X_LIN + 3


def test_gp_population_evolves():
    one = SymbolicRegressor(population_size=50, generations=1, max_depth=4, seed=3).fit(X_LIN, Y_LIN)
    many = SymbolicRegressor(population_size=50, generations=30, max_depth=4, seed=3).fit(X_LIN, Y_LIN)
    assert many.fitness_ <= one.fitness_
    assert many.history_[-1] < many.history_[0]
    assert many.history_[0] == one.history_[0]


def test_gp_independent_of_global_random():
    random.seed(0)
    m1 = SymbolicRegressor(population_size=30, generations=5, seed=5).fit(X_LIN, Y_LIN)
    random.seed(999)
    m2 = SymbolicRegressor(population_size=30, generations=5, seed=5).fit(X_LIN, Y_LIN)
    assert m1.expression_ == m2.expression_
    np.testing.assert_array_equal(m1.history_, m2.history_)


def test_gp_tiny_population():
    model = SymbolicRegressor(population_size=2, tournament_size=2, generations=5, seed=0).fit(X_LIN, Y_LIN)
    assert len(model.history_) == 6


@pytest.mark.parametrize("max_depth", [1, 2, 4])
def test_gp_depth_limit(max_depth):
    model = SymbolicRegressor(population_size=40, generations=10, max_depth=max_depth, seed=1).fit(X_LIN, Y_LIN)
    assert model.best_tree_.get_depth() <= max_depth


# ---------------------------------------------------------------- 3. binary genetic algorithm


def test_ga_low_crossover_keeps_population_size():
    res = GeneticAlgorithm(population_size=20, generations=30, crossover_rate=0.3, seed=0).minimize(
        sphere, [(-2, 2)] * 2
    )
    assert res.nfev == 20 + 30 * (20 - 1)


def test_ga_roulette_improves_and_returns_best():
    res = GeneticAlgorithm(population_size=30, generations=30, selection="roulette", seed=0).minimize(
        sphere, [(-5.12, 5.12)] * 3
    )
    assert res.history[-1] < res.history[0]
    assert res.fun == res.history.min()


def test_ga_invalid_selection():
    with pytest.raises(ValueError):
        GeneticAlgorithm(selection="bogus")


def test_ga_per_variable_bounds():
    res = GeneticAlgorithm(population_size=10, generations=10, seed=0).minimize(sphere, [(0, 1), (10, 20)])
    assert 0 <= res.x[0] <= 1
    assert 10 <= res.x[1] <= 20


def test_ga_decode_extremes():
    bounds = np.array([[-3.0, 7.0], [0.5, 0.75]])
    zeros = decode_binary(np.zeros((1, 32), dtype=np.uint8), bounds, 16)
    ones = decode_binary(np.ones((1, 32), dtype=np.uint8), bounds, 16)
    np.testing.assert_array_equal(zeros[0], bounds[:, 0])
    np.testing.assert_array_equal(ones[0], bounds[:, 1])


def test_ga_best_so_far_is_tracked():
    res = GeneticAlgorithm(population_size=10, generations=20, mutation_rate=0.5, seed=0).minimize(
        sphere, [(-1, 1)] * 2
    )
    assert res.fun == res.history.min()
    assert np.all(np.diff(res.history) <= 0)


# ---------------------------------------------------------------- 4. quantum genetic algorithm


def test_qga_minimize_finds_minimum_not_maximum():
    res = QuantumGeneticAlgorithm(population_size=20, generations=60, seed=0).minimize(bump_1d, [(-2, 2)])
    assert res.x[0] < 0
    assert res.fun < -1.5


def test_qga_multivariable():
    res = QuantumGeneticAlgorithm(population_size=10, generations=20, seed=0).minimize(sphere, [(-1, 1)] * 3)
    assert res.x.shape == (3,)
    assert res.history[-1] < res.history[0]


def test_qga_observe_probability():
    rng = np.random.default_rng(0)
    assert 0.48 <= observe(np.full((200, 200), np.pi / 4), rng).mean() <= 0.52
    assert observe(np.full((200, 200), np.pi / 2 - 0.05), rng).mean() > 0.99


# ---------------------------------------------------------------- 5. EDA


def test_eda_returned_x_matches_fun():
    for seed in range(3):
        res = EDA(population_size=10, generations=10, seed=seed).minimize(sphere, [(-3, 3)] * 4)
        assert res.fun == sphere(res.x)


def test_eda_optimizes_arbitrary_function():
    res = EDA(population_size=30, generations=40, seed=0).minimize(sphere, [(-5, 5)] * 2)
    assert res.fun < 1e-2


# ---------------------------------------------------------------- 6. differential evolution


def test_de_population_too_small():
    with pytest.raises(ValueError):
        DifferentialEvolution(population_size=3)


def test_de_minimum_population():
    res = DifferentialEvolution(population_size=4, generations=10, seed=0).minimize(sphere, [(-1, 1)] * 2)
    assert res.nfev == 4 * 11


def test_de_nfev_one_evaluation_per_trial():
    calls = []

    def f(x):
        calls.append(1)
        return sphere(x)

    res = DifferentialEvolution(population_size=10, generations=7, seed=0).minimize(f, [(-1, 1)] * 2)
    assert res.nfev == len(calls) == 10 * 8


def test_de_zero_crossover_improves():
    res = DifferentialEvolution(population_size=10, generations=30, crossover=0.0, seed=0).minimize(
        sphere, [(-5, 5)] * 3
    )
    assert res.history[-1] < res.history[0]


def test_de_dimension_from_bounds():
    res = DifferentialEvolution(population_size=10, generations=3, seed=0).minimize(sphere, [(-1, 1)] * 5)
    assert res.x.shape == (5,)


def test_de_returns_result_with_fitness():
    res = DifferentialEvolution(population_size=10, generations=3, seed=0).minimize(sphere, [(-1, 1)] * 2)
    assert isinstance(res, relaxgen.OptimizeResult)
    assert res.fun == sphere(res.x)


# ---------------------------------------------------------------- 7. legacy API removed


def test_legacy_api_removed():
    assert not hasattr(relaxgen, "GEN")
    assert not hasattr(relaxgen, "RelaxGEN")
    # A leftover relax_gen/__pycache__ only yields an empty namespace package (origin None).
    spec = importlib.util.find_spec("relax_gen")
    assert spec is None or spec.origin is None
