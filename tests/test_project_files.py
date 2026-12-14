"""Checks of CHANGELOG, CONTRIBUTING, README, workflows and package markers (DESIGN §26, §27, §28.4)."""

import re

import pytest

DOCS_URL = "https://luispablo54.github.io/relax_gen/"
README_BADGES = [
    "[![CI](https://github.com/LuisPablo54/relax_gen/actions/workflows/ci.yml/badge.svg?branch=main)]"
    "(https://github.com/LuisPablo54/relax_gen/actions/workflows/ci.yml)",
    "[![Docs](https://github.com/LuisPablo54/relax_gen/actions/workflows/docs.yml/badge.svg?branch=main)]"
    "(https://luispablo54.github.io/relax_gen/)",
    "[![PyPI Version](https://img.shields.io/pypi/v/relax-gen?color=blue)](https://pypi.org/project/relax-gen/)",
    "[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)",
    "[![License](https://img.shields.io/github/license/LuisPablo54/relax_gen)]"
    "(https://github.com/LuisPablo54/relax_gen/blob/main/LICENSE)",
    "[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
    "(https://colab.research.google.com/github/LuisPablo54/relax_gen/blob/main/quickstart.ipynb)",
]
SPHINX_ROLES = (":meth:", ":func:", ":class:", ":attr:", ":mod:")
# Inline links and images: [text](target) / ![alt](target); also reference definitions "[id]: target".
LINK_RE = re.compile(r"!?\[(?:[^\[\]]|\[[^\[\]]*\])*\]\(\s*<?([^)\s>]+)")
REF_DEF_RE = re.compile(r"^\s{0,3}\[[^\]]+\]:\s+(\S+)", re.M)
FENCE_RE = re.compile(r"^```.*?^```[ \t]*$", re.M | re.S)
INLINE_CODE_RE = re.compile(r"`[^`\n]*`")


def _read(path):
    return path.read_text(encoding="utf-8")


def _links(text):
    text = INLINE_CODE_RE.sub("", FENCE_RE.sub("", text))
    return LINK_RE.findall(text) + REF_DEF_RE.findall(text)


def _relative_links(text, allow_anchors):
    bad = []
    for target in _links(text):
        if re.match(r"^https?://", target):
            continue
        if allow_anchors and target.startswith("#"):
            continue
        bad.append(target)
    return bad


def test_link_helper():
    text = ("[a](https://x.org) ![b](img.png) [c](#anchor) [![d](https://i.svg)](docs/x.md)\n[e]: https://y.org\n"
            "`f[0](x)`\n```python\ng[0](y)\n```\n")
    assert sorted(_relative_links(text, allow_anchors=True)) == ["docs/x.md", "img.png"]


# ---------------------------------------------------------------- CHANGELOG


def test_changelog(repo_root):
    text = _read(repo_root / "CHANGELOG.md")
    assert text.startswith("# Changelog")
    assert re.search(r"^## \[Unreleased\]\s*$", text, re.M)
    assert re.search(r"^## \[1\.1\.0\] - \d{4}-\d{2}-\d{2}\s*$", text, re.M)
    assert re.search(r"^## \[1\.0\.0\] - 2026-12-13\s*$", text, re.M)
    assert re.search(r"^## \[0\.4\.1\] - 2026-01-25\s*$", text, re.M)
    assert "https://keepachangelog.com/" in text
    assert _relative_links(text, allow_anchors=False) == []


# ---------------------------------------------------------------- CONTRIBUTING


@pytest.mark.parametrize("snippet", [
    'pip install -e ".[dev]"', "pytest", "ruff check .", "mypy", "mkdocs build --strict",
    "python scripts/execute_notebook.py", "actionlint", "GitHub Pages",
])
def test_contributing_mentions(repo_root, snippet):
    assert snippet in _read(repo_root / "CONTRIBUTING.md")


def test_contributing_trusted_publishing_and_links(repo_root):
    text = _read(repo_root / "CONTRIBUTING.md")
    assert "trusted publish" in text.lower()
    assert _relative_links(text, allow_anchors=False) == []


# ---------------------------------------------------------------- README


@pytest.mark.parametrize("badge", README_BADGES, ids=["ci", "docs", "pypi", "python", "license", "colab"])
def test_readme_badges(repo_root, badge):
    assert badge in _read(repo_root / "README.md")


def test_readme_links(repo_root):
    text = _read(repo_root / "README.md")
    assert DOCS_URL in text
    assert "quickstart.ipynb" in text
    assert "3.11+" in text
    assert _relative_links(text, allow_anchors=True) == []


# ---------------------------------------------------------------- workflows


@pytest.fixture
def workflows(repo_root):
    yaml = pytest.importorskip("yaml")
    wf_dir = repo_root / ".github" / "workflows"
    return {name: yaml.safe_load(_read(wf_dir / name)) for name in ("ci.yml", "docs.yml", "release.yml")}


def _on(wf):
    return wf.get("on", wf.get(True))


def _uses(wf):
    return [step["uses"] for job in wf["jobs"].values() for step in job.get("steps", []) if "uses" in step]


def test_ci_workflow(workflows):
    ci = workflows["ci.yml"]
    assert set(ci["jobs"]) == {"lint", "typecheck", "tests", "notebook", "docs", "build"}
    matrix = ci["jobs"]["tests"]["strategy"]["matrix"]
    combos = {(os_, py) for os_ in matrix.get("os", []) for py in matrix.get("python-version", [])}
    combos |= {(inc["os"], inc["python-version"]) for inc in matrix.get("include", [])}
    for py in ("3.11", "3.12", "3.13", "3.14"):
        assert ("ubuntu-latest", py) in combos
    assert ("windows-latest", "3.13") in combos
    assert ("macos-latest", "3.13") in combos
    nb_steps = ci["jobs"]["notebook"]["steps"]
    assert any(step.get("env", {}).get("RELAXGEN_REQUIRE_NOTEBOOK") == "1" for step in nb_steps) or \
        ci["jobs"]["notebook"].get("env", {}).get("RELAXGEN_REQUIRE_NOTEBOOK") == "1"


def test_docs_workflow(workflows):
    docs = workflows["docs.yml"]
    on = _on(docs)
    assert "main" in on["push"]["branches"]
    assert docs["permissions"]["pages"] == "write"
    assert docs["permissions"]["id-token"] == "write"


def test_release_workflow(workflows):
    release = workflows["release.yml"]
    assert _on(release)["release"]["types"] == ["published"]
    publish = release["jobs"]["publish"]
    assert publish["environment"]["name"] == "pypi"
    assert publish["permissions"] == {"id-token": "write"}
    steps = [s for s in publish["steps"] if s.get("uses") == "pypa/gh-action-pypi-publish@release/v1"]
    assert len(steps) == 1
    assert "password" not in (steps[0].get("with") or {})


def test_actions_pinned_to_major(workflows):
    for name, wf in workflows.items():
        for uses in _uses(wf):
            if uses == "pypa/gh-action-pypi-publish@release/v1":
                continue
            assert re.search(r"@v\d+$", uses), (name, uses)


# ---------------------------------------------------------------- package


def test_py_typed_marker(repo_root):
    assert (repo_root / "relaxgen" / "py.typed").is_file()


def test_no_sphinx_roles_in_docstrings(repo_root):
    found = [(p.relative_to(repo_root).as_posix(), role) for p in sorted((repo_root / "relaxgen").rglob("*.py"))
             for role in SPHINX_ROLES if role in _read(p)]
    assert found == []
