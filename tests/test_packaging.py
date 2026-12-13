import importlib
import tomllib

import pytest

import relaxgen

MODULES = [
    "relaxgen.api",
    "relaxgen.core",
    "relaxgen.core.result",
    "relaxgen.core.bounds",
    "relaxgen.core.objective",
    "relaxgen.core.rng",
    "relaxgen.core.validation",
    "relaxgen.core.tracking",
    "relaxgen.core.log",
    "relaxgen.core.base",
    "relaxgen.algorithms",
    "relaxgen.algorithms.genetic",
    "relaxgen.algorithms.quantum",
    "relaxgen.algorithms.differential_evolution",
    "relaxgen.algorithms.eda",
    "relaxgen.algorithms.symbolic_regression",
    "relaxgen.utils",
    "relaxgen.utils.curve_fitting",
]


@pytest.fixture
def pyproject(repo_root):
    with open(repo_root / "pyproject.toml", "rb") as fh:
        return tomllib.load(fh)


@pytest.mark.parametrize("name", MODULES)
def test_module_importable(name):
    importlib.import_module(name)


@pytest.mark.parametrize(
    "name",
    [
        "relaxgen.gen",
        "relaxgen.algorithms.binary",
        "relaxgen.algorithms.diff_evolution",
        "relaxgen.algorithms.genetic_prog",
    ],
)
def test_removed_modules(name):
    with pytest.raises(ImportError):
        importlib.import_module(name)


def test_core_reexports():
    import relaxgen.core as core

    for name in ("OptimizeResult", "normalize_bounds", "Objective", "make_rng", "validate_seed", "check_int",
                 "check_float", "check_choice", "check_verbose", "BestTracker", "LOGGER", "setup_verbose",
                 "BaseOptimizer"):
        assert hasattr(core, name), name


def test_algorithms_reexports():
    import relaxgen.algorithms as algorithms

    for name in ("GeneticAlgorithm", "QuantumGeneticAlgorithm", "DifferentialEvolution", "EDA",
                 "SymbolicRegressor", "Node", "protected_div", "OPERATORS"):
        assert hasattr(algorithms, name), name


def test_project_metadata(pyproject):
    project = pyproject["project"]
    assert project["name"] == "relax-gen"
    assert project["requires-python"] == ">=3.11"
    assert "pandas" not in " ".join(project["dependencies"])
    assert any(dep.startswith("pytest") for dep in project["optional-dependencies"]["test"])


def test_setuptools_package_discovery(pyproject):
    setuptools_cfg = pyproject["tool"]["setuptools"]
    assert "packages" not in setuptools_cfg or isinstance(setuptools_cfg["packages"], dict)
    assert setuptools_cfg["packages"]["find"]["include"] == ["relaxgen*"]


def test_pytest_config(pyproject):
    ini = pyproject["tool"]["pytest"]["ini_options"]
    assert ini["testpaths"] == ["tests"]


def test_readme_mentions_python_version(repo_root):
    readme = (repo_root / "README.md").read_text(encoding="utf-8")
    assert "3.11+" in readme
    assert "alg_stn_bin" not in readme


def test_version_attribute():
    assert relaxgen.__version__ == "1.0.0"
