# Contributing to RelaxGEN

Thank you for helping improve RelaxGEN! This guide explains how to set up a development environment, run the
checks that CI runs, and prepare a release.

## Development setup

```bash
git clone https://github.com/LuisPablo54/relax_gen.git
cd relax_gen
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -e ".[dev]"
```

The `dev` extra installs everything below: the `test`, `docs` and `notebook` extras, plus ruff, mypy, build and
twine. Python 3.11 or newer is required.

## Running tests

```bash
pytest                    # full suite
pytest -m "not slow"      # skip the slow tests (e.g. building a wheel)
pytest -m notebook        # execute quickstart.ipynb (needs the "notebook" extra)
```

The notebook test is skipped when its dependencies are missing; set `RELAXGEN_REQUIRE_NOTEBOOK=1` to make it fail
instead (CI does this). The only registered markers are `slow` and `notebook`; pytest runs with `--strict-markers`.

## Lint and types

```bash
ruff check .          # lint (use "ruff check --fix ." to apply automatic fixes)
mypy                  # type check relaxgen/ in strict mode
```

Both must report no issues. `ruff format` is not used: keep the existing style (hanging indentation aligned with
the opening bracket, at most 120 columns).

## Documentation

The site is built with MkDocs Material and mkdocstrings (numpy-style docstrings).

```bash
mkdocs serve              # live preview at http://127.0.0.1:8000/
mkdocs build --strict     # must finish without warnings
```

Every `python` code block in `docs/` and in `README.md` is executed by the test suite:

- Blocks of the same page run in order in a shared namespace; they never see names from other pages.
- Put `<!-- no-run -->` on the line right before a `python` block to exclude it (old 0.4.x code, pseudo-code).
- Use only `numpy` and `relaxgen`, fixed seeds and small problem sizes; do not indent `python` blocks.
- Cross-reference API objects with mkdocstrings links such as ``[`minimize`][relaxgen.minimize]``, never with
  Sphinx roles.

## Quickstart notebook

`quickstart.ipynb` is saved with its outputs so that it renders on GitHub. After editing it, re-execute it and save
the outputs with:

```bash
python scripts/execute_notebook.py
```

It must run from top to bottom in less than 60 seconds.

## Workflows

The GitHub Actions workflows live in `.github/workflows/`. Validate them locally with
[actionlint](https://github.com/rhysd/actionlint):

```bash
python -m pip install actionlint-py
actionlint
```

## Conventions

- English in code, docstrings, documentation and the notebook.
- Concise numpy-style docstrings and few comments.
- Hyperparameters are keyword-only in every constructor (`def __init__(self, *, ...)`).
- Randomness only through the `numpy.random.Generator` received by the algorithm: never `random`,
  `np.random.seed` or the global `np.random` functions.
- No `print` in the library; progress output goes through the `"relaxgen"` logger.
- Lines of at most 120 columns.
- Results must stay reproducible: the golden results in `tests/data/golden_v1_0.json` are not regenerated without an
  explicit decision, so refactors must keep the same random-number consumption and floating-point operations.
- The internal design specification (in Spanish) is
  [docs/DESIGN.md](https://github.com/LuisPablo54/relax_gen/blob/main/docs/DESIGN.md).

## Pull requests

1. Fork the repository and create a branch from `main`.
2. Write commits in the [Conventional Commits](https://www.conventionalcommits.org/) style: `feat:`, `fix:`,
   `docs:`, `test:`, `refactor:`, `chore:`.
3. Make sure tests, `ruff check .`, `mypy` and `mkdocs build --strict` pass.
4. Add an entry under `## [Unreleased]` in
   [CHANGELOG.md](https://github.com/LuisPablo54/relax_gen/blob/main/CHANGELOG.md).
5. Open the pull request and wait for CI to be green.

## Releasing (maintainers)

Releases are published to PyPI by `.github/workflows/release.yml` with trusted publishing (OIDC, no API tokens), and
the documentation is deployed to GitHub Pages by `.github/workflows/docs.yml` on every push to `main`.

### One-time setup

1. **PyPI trusted publisher**: on
   https://pypi.org/manage/project/relax-gen/settings/publishing/ choose "Add a new publisher", then GitHub with
   Owner `LuisPablo54`, Repository `relax_gen`, Workflow name `release.yml` and Environment name `pypi`.
2. **GitHub environment**: Settings, Environments, New environment `pypi` (optionally add required reviewers and
   restrict it to `v*` tags).
3. **GitHub Pages**: Settings, Pages, Build and deployment, Source: **GitHub Actions**. The next push to `main` (or
   "Run workflow" on the `Docs` workflow) publishes https://luispablo54.github.io/relax_gen/.
4. Optional: in Settings, General, "About", set Website to the documentation URL, and disable the Wiki or point it
   to the site.

### Publishing a version

1. Bump `version` in `pyproject.toml` and `__version__` in `relaxgen/__init__.py`, and update the version checked by
   the smoke test in `.github/workflows/ci.yml`.
2. In `CHANGELOG.md`, move the `Unreleased` entries to a new `## [X.Y.Z] - YYYY-MM-DD` section and update the links
   at the bottom.
3. Merge to `main` with CI green.
4. Releases, "Draft a new release": create the tag `vX.Y.Z` on `main`, title `RelaxGEN X.Y.Z`, use the changelog
   section as release notes, and "Publish release". The release workflow builds the distribution, checks that the
   tag matches `v{version}` and publishes it to PyPI.
5. Check `pip install relax-gen==X.Y.Z` in a clean environment and the quickstart notebook in Google Colab. If the
   actual release date differs from the one in the changelog, fix it in a follow-up commit.
