"""Checks of the root ``quickstart.ipynb`` notebook (DESIGN §25, §28.2)."""

import copy
import importlib
import json
import os
import re
import time

import pytest

CODE_IDS = [
    "setup", "minimize", "result", "maximize", "compare", "convergence-plot", "vectorized", "constraints",
    "integers", "early-stopping", "curve-fitting", "symbolic-regression",
]
COLAB_BADGE = ("[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
               "(https://colab.research.google.com/github/LuisPablo54/relax_gen/blob/main/quickstart.ipynb)")
DOCS_URL = "https://luispablo54.github.io/relax_gen/"
KEBAB_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
LOCAL_PATHS = ("/home/", "/tmp/", "/Users/", "C:\\")
MAX_BYTES = 300 * 1024
MAX_SECONDS = 60


@pytest.fixture
def nb_path(repo_root):
    return repo_root / "quickstart.ipynb"


@pytest.fixture
def nb_raw(nb_path):
    return nb_path.read_text(encoding="utf-8")


def _source(cell):
    src = cell["source"]
    return src if isinstance(src, str) else "".join(src)


def _text(output):
    text = output["text"] if output["output_type"] == "stream" else output.get("data", {}).get("text/plain", "")
    return text if isinstance(text, str) else "".join(text)


def _setup_text(cells):
    setup = next(c for c in cells if c["cell_type"] == "code" and c["id"] == "setup")
    return "".join(_text(o) for o in setup["outputs"])


def test_notebook_is_clean_and_saved_with_outputs(nb_path, nb_raw):
    assert nb_path.stat().st_size < MAX_BYTES
    nb = json.loads(nb_raw)
    assert nb["nbformat"] == 4
    assert nb["nbformat_minor"] >= 5
    meta = nb["metadata"]
    assert meta["kernelspec"] == {"name": "python3", "display_name": "Python 3", "language": "python"}
    assert meta["language_info"] == {"name": "python", "pygments_lexer": "ipython3"}
    assert "widgets" not in meta
    for path in LOCAL_PATHS:
        assert path not in nb_raw, path

    cells = nb["cells"]
    ids = [c["id"] for c in cells]
    assert len(ids) == len(set(ids))
    assert all(KEBAB_RE.match(i) for i in ids), ids
    assert not [c["id"] for c in cells if "execution" in c.get("metadata", {})]

    code = [c for c in cells if c["cell_type"] == "code"]
    assert [c["id"] for c in code] == CODE_IDS
    assert [c["execution_count"] for c in code] == list(range(1, len(code) + 1))
    n_png = 0
    for cell in code:
        assert cell["outputs"], cell["id"]
        for out in cell["outputs"]:
            assert out["output_type"] != "error", cell["id"]
            assert not (out["output_type"] == "stream" and out["name"] == "stderr"), cell["id"]
            n_png += "image/png" in out.get("data", {})
    assert n_png >= 1

    first = cells[0]
    assert first["cell_type"] == "markdown"
    assert COLAB_BADGE in _source(first)
    assert DOCS_URL in _source(first)
    for cell in cells:
        src = _source(cell)
        for forbidden in ("tests/", "benchmarks", "data.csv"):
            assert forbidden not in src, (cell["id"], forbidden)
    assert _setup_text(cells).startswith("RelaxGEN 1.1.0")


def _require(name):
    if os.environ.get("RELAXGEN_REQUIRE_NOTEBOOK") == "1":
        return importlib.import_module(name)
    return pytest.importorskip(name)


@pytest.mark.notebook
def test_notebook_executes(repo_root, nb_raw):
    nbclient = _require("nbclient")
    nbformat = _require("nbformat")
    _require("ipykernel")
    _require("matplotlib")
    kernelspec = _require("jupyter_client.kernelspec")
    try:
        kernelspec.KernelSpecManager().get_kernel_spec("python3")
    except kernelspec.NoSuchKernel:
        if os.environ.get("RELAXGEN_REQUIRE_NOTEBOOK") == "1":
            raise
        pytest.skip("no 'python3' Jupyter kernelspec available")

    nb = nbformat.reads(nb_raw, as_version=4)
    run = copy.deepcopy(nb)
    start = time.perf_counter()
    nbclient.NotebookClient(run, timeout=120, kernel_name="python3",
                            resources={"metadata": {"path": str(repo_root)}}).execute()
    elapsed = time.perf_counter() - start
    assert elapsed < MAX_SECONDS, elapsed
    errors = [(c.get("id"), o.get("ename")) for c in run.cells if c.cell_type == "code"
              for o in c.outputs if o.output_type == "error"]
    assert not errors, errors
    assert "RelaxGEN 1.1.0" in _setup_text(run.cells)
