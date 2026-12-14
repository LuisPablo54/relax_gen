"""Static checks of ``mkdocs.yml`` and the documentation pages (DESIGN §24, §28.3)."""

import importlib
import re

import pytest

yaml = pytest.importorskip("yaml")

SITE_URL = "https://luispablo54.github.io/relax_gen/"

EXPECTED_NAV = [
    "index.md",
    "installation.md",
    "quickstart.md",
    "guide/choosing-an-algorithm.md",
    "guide/objective-functions.md",
    "guide/bounds.md",
    "guide/constraints.md",
    "guide/integer-variables.md",
    "guide/early-stopping.md",
    "guide/reproducibility.md",
    "guide/logging.md",
    "guide/curve-fitting.md",
    "guide/symbolic-regression.md",
    "guide/custom-operators.md",
    "api/index.md",
    "api/shortcuts.md",
    "api/optimizers.md",
    "api/symbolic-regression.md",
    "api/results.md",
    "api/curve-fitting.md",
    "api/core.md",
    "migration.md",
    "changelog.md",
    "contributing.md",
]

EXPECTED_DIRECTIVES = {
    "api/shortcuts.md": ["relaxgen.minimize", "relaxgen.maximize", "relaxgen.api.METHODS"],
    "api/optimizers.md": ["relaxgen.BaseOptimizer", "relaxgen.DifferentialEvolution", "relaxgen.EDA",
                          "relaxgen.GeneticAlgorithm", "relaxgen.QuantumGeneticAlgorithm"],
    "api/symbolic-regression.md": ["relaxgen.SymbolicRegressor", "relaxgen.algorithms.Node",
                                   "relaxgen.algorithms.OPERATORS", "relaxgen.algorithms.UNARY_OPERATORS",
                                   "relaxgen.algorithms.protected_div", "relaxgen.algorithms.protected_exp",
                                   "relaxgen.algorithms.protected_log", "relaxgen.algorithms.protected_sqrt"],
    "api/results.md": ["relaxgen.OptimizeResult", "relaxgen.core.GenerationState", "relaxgen.core.RegressionState"],
    "api/curve-fitting.md": ["relaxgen.curve_fit_objective", "relaxgen.utils.polynomial", "relaxgen.utils.exponential",
                             "relaxgen.utils.sine"],
    "api/core.md": ["relaxgen.core.normalize_bounds", "relaxgen.core.normalize_integrality",
                    "relaxgen.core.normalize_constraints", "relaxgen.core.apply_boundary", "relaxgen.core.deb_fitness",
                    "relaxgen.core.best_index", "relaxgen.core.better_or_equal", "relaxgen.algorithms.decode_binary",
                    "relaxgen.algorithms.observe"],
}

DIRECTIVE_RE = re.compile(r"^:::\s+(\S+)\s*$", re.M)


@pytest.fixture
def config(repo_root):
    return yaml.safe_load((repo_root / "mkdocs.yml").read_text(encoding="utf-8"))


@pytest.fixture
def docs_dir(repo_root):
    return repo_root / "docs"


def _flatten(nav):
    out = []
    for item in nav:
        if isinstance(item, str):
            out.append(item)
            continue
        for value in item.values():
            out.extend(_flatten(value) if isinstance(value, list) else [value])
    return out


def _directives(path):
    return DIRECTIVE_RE.findall(path.read_text(encoding="utf-8"))


def _resolve(dotted):
    parts = dotted.split(".")
    for i in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:i]))
        except ImportError:
            continue
        for attr in parts[i:]:
            obj = getattr(obj, attr)
        return obj
    raise ImportError(dotted)


def test_nav_matches_contract(config, docs_dir):
    nav = _flatten(config["nav"])
    assert nav == EXPECTED_NAV
    for page in nav:
        assert (docs_dir / page).is_file(), page


def test_every_page_is_in_nav(config, docs_dir):
    nav = set(_flatten(config["nav"]))
    pages = {p.relative_to(docs_dir).as_posix() for p in docs_dir.rglob("*.md")} - {"DESIGN.md"}
    assert pages - nav == set()


def test_site_settings(config):
    assert config["site_url"] == SITE_URL
    assert "DESIGN.md" in config["exclude_docs"]
    assert config["theme"]["name"] == "material"


def test_mkdocstrings_numpy_style(config):
    plugins = {}
    for plugin in config["plugins"]:
        plugins.update(plugin if isinstance(plugin, dict) else {plugin: {}})
    python = plugins["mkdocstrings"]["handlers"]["python"]
    assert python["options"]["docstring_style"] == "numpy"


@pytest.mark.parametrize("page, source", [("changelog.md", "CHANGELOG.md"), ("contributing.md", "CONTRIBUTING.md")])
def test_included_root_files(docs_dir, page, source):
    text = (docs_dir / page).read_text(encoding="utf-8")
    assert f'--8<-- "{source}"' in text


def test_api_directives_match_contract(docs_dir):
    found = {p.relative_to(docs_dir).as_posix(): _directives(p)
             for p in sorted((docs_dir / "api").glob("*.md")) if _directives(p)}
    assert found == EXPECTED_DIRECTIVES
    assert _directives(docs_dir / "api" / "index.md") == []


@pytest.mark.parametrize("dotted", sorted({d for ds in EXPECTED_DIRECTIVES.values() for d in ds}))
def test_api_directives_importable(dotted):
    _resolve(dotted)
