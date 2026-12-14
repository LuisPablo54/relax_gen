# Installation

RelaxGEN requires **Python 3.11+** and depends only on NumPy.

```bash
pip install relax-gen
```

The distribution is called `relax-gen`; the package you import is `relaxgen`.

!!! note "Until 1.1.0 is on PyPI"
    PyPI may still serve an old 0.4.x release, which has a different API. Install the current version from GitHub:

    ```bash
    pip install "git+https://github.com/LuisPablo54/relax_gen"
    ```

Check the installed version:

```python
import relaxgen

print(relaxgen.__version__)   # 1.1.0
```

## Optional extras

The library itself never needs them; they install the tools used to develop RelaxGEN.

| Extra | Installs | Use it to |
|---|---|---|
| `test` | pytest, PyYAML, setuptools | run the test suite |
| `docs` | MkDocs, Material for MkDocs, mkdocstrings | build this documentation site |
| `notebook` | nbclient, nbformat, ipykernel, matplotlib | run and regenerate `quickstart.ipynb` |
| `dev` | all of the above plus ruff, mypy, build, twine | contribute to RelaxGEN |

```bash
pip install "relax-gen[notebook]"
```

## Development install

Clone the repository and install it in editable mode with every development tool:

```bash
git clone https://github.com/LuisPablo54/relax_gen.git
cd relax_gen
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -e ".[dev]"
```

See [Contributing](contributing.md) for how to run the tests, the linters and the documentation build.
