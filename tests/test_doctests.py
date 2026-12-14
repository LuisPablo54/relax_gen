"""Run the ``>>>`` examples of the relaxgen docstrings (DESIGN §28.3)."""

import doctest
import importlib
import pkgutil

import relaxgen

MIN_EXAMPLES = 9


def _module_names():
    names = ["relaxgen"]
    names += [info.name for info in pkgutil.walk_packages(relaxgen.__path__, prefix="relaxgen.")]
    return sorted(names)


def test_docstring_examples_pass():
    attempted = 0
    failures = []
    for name in _module_names():
        module = importlib.import_module(name)
        result = doctest.testmod(module, optionflags=doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE, verbose=False)
        attempted += result.attempted
        if result.failed:
            failures.append(f"{name}: {result.failed} failed")
    assert not failures, failures
    assert attempted >= MIN_EXAMPLES, attempted
