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
    assert relaxgen.__version__ == "1.1.0"


# ---------------------------------------------------------------- phase 3 metadata (DESIGN §23, §28.4)


def test_project_urls(pyproject):
    urls = pyproject["project"]["urls"]
    assert set(urls) == {"Homepage", "Documentation", "Repository", "Issues", "Changelog"}
    assert urls["Documentation"] == "https://luispablo54.github.io/relax_gen/"


def test_license_and_classifiers(pyproject):
    project = pyproject["project"]
    assert project["license"] == "MIT"
    classifiers = project["classifiers"]
    assert not [c for c in classifiers if c.startswith("License ::")]
    for py in ("3.11", "3.12", "3.13", "3.14"):
        assert f"Programming Language :: Python :: {py}" in classifiers
    assert "Typing :: Typed" in classifiers
    assert project["keywords"]


@pytest.mark.parametrize("extra, packages", [
    ("test", ["pytest"]),
    ("docs", ["mkdocstrings"]),
    ("notebook", ["nbclient", "ipykernel"]),
    ("dev", ["ruff", "mypy"]),
])
def test_optional_dependencies(pyproject, extra, packages):
    deps = pyproject["project"]["optional-dependencies"][extra]
    for package in packages:
        assert any(dep.startswith(package) for dep in deps), (extra, package)


def test_py_typed_package_data(pyproject):
    assert "py.typed" in pyproject["tool"]["setuptools"]["package-data"]["relaxgen"]


def test_build_system(pyproject):
    assert pyproject["build-system"]["requires"] == ["setuptools>=77.0"]


def test_pytest_markers_registered(pyproject):
    markers = pyproject["tool"]["pytest"]["ini_options"]["markers"]
    assert sorted(m.split(":")[0].strip() for m in markers) == ["notebook", "slow"]


def test_tool_config(pyproject):
    assert pyproject["tool"]["ruff"]["line-length"] == 120
    assert pyproject["tool"]["mypy"]["strict"] is True
