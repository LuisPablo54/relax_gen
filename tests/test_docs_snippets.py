"""Execute the ``python`` code blocks of the documentation and the README (DESIGN §24.5, §28.3)."""

import logging
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = REPO_ROOT / "docs"
NO_RUN = "<!-- no-run -->"
OPEN_RE = re.compile(r"^```python(?: .*)?$")
INDENTED_OPEN_RE = re.compile(r"^\s+```python")


def _markdown_files():
    files = sorted(p for p in DOCS_DIR.rglob("*.md") if p.name != "DESIGN.md")
    readme = REPO_ROOT / "README.md"
    if readme.exists():
        files.append(readme)
    return files


def _rel(path):
    return path.relative_to(REPO_ROOT).as_posix()


def extract_blocks(text):
    """Return ``(line_number, code)`` for every executable ``python`` block of a markdown text."""
    lines = text.splitlines()
    blocks = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("```"):
            runnable = OPEN_RE.match(line) is not None and (i == 0 or lines[i - 1] != NO_RUN)
            start = i + 1
            i += 1
            while i < len(lines) and lines[i] != "```":
                i += 1
            if i >= len(lines):
                raise AssertionError(f"unclosed code block opened at line {start}")
            if runnable:
                blocks.append((start + 1, "\n".join(lines[start:i]) + "\n"))
        i += 1
    return blocks


def _read(path):
    return path.read_text(encoding="utf-8")


def test_extract_blocks_rules():
    text = "\n".join([
        "# Title",
        "```python",
        "a = 1",
        "```",
        NO_RUN,
        "```python",
        "raise RuntimeError",
        "```",
        "```bash",
        "pip install relax-gen",
        "```",
        '```python title="x.py"',
        "b = a + 1",
        "```",
        "```pycon",
        ">>> 1",
        "```",
    ])
    assert extract_blocks(text) == [(3, "a = 1\n"), (13, "b = a + 1\n")]


@pytest.fixture
def isolated_logging():
    pkg = logging.getLogger("relaxgen")
    root = logging.getLogger()
    saved = (list(pkg.handlers), pkg.level, pkg.propagate, list(root.handlers), root.level)
    yield
    pkg.handlers[:], pkg.level, pkg.propagate = saved[0], saved[1], saved[2]
    root.handlers[:], root.level = saved[3], saved[4]


@pytest.mark.parametrize("path", _markdown_files(), ids=_rel)
def test_code_blocks_run(path, tmp_path, monkeypatch, capsys, isolated_logging):
    blocks = extract_blocks(_read(path))
    namespace = {"__name__": "__docs__"}
    monkeypatch.chdir(tmp_path)
    for line, code in blocks:
        exec(compile(code, f"{_rel(path)}:{line}", "exec"), namespace)
    capsys.readouterr()


@pytest.mark.parametrize("path", _markdown_files(), ids=_rel)
def test_no_indented_python_blocks(path):
    bad = [n for n, line in enumerate(_read(path).splitlines(), 1) if INDENTED_OPEN_RE.match(line)]
    assert not bad, f"indented ```python blocks at lines {bad}"


def test_guide_pages_have_runnable_blocks():
    pages = [*sorted((DOCS_DIR / "guide").glob("*.md")), DOCS_DIR / "quickstart.md"]
    assert len(pages) > 1, "docs/guide/ has no pages"
    for page in pages:
        assert page.is_file(), _rel(page)
        assert extract_blocks(_read(page)), f"{_rel(page)} has no runnable python block"


def test_readme_has_runnable_blocks():
    assert len(extract_blocks(_read(REPO_ROOT / "README.md"))) >= 2
