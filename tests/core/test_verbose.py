import contextlib
import logging
import sys

import numpy as np
import pytest

from benchmarks import sphere
from relaxgen import EDA, DifferentialEvolution, GeneticAlgorithm, QuantumGeneticAlgorithm, SymbolicRegressor
from relaxgen.core import LOGGER, setup_verbose

ALL_CLASSES = [GeneticAlgorithm, QuantumGeneticAlgorithm, DifferentialEvolution, EDA, SymbolicRegressor]


def test_logger_name():
    assert LOGGER is logging.getLogger("relaxgen")
    assert any(isinstance(h, logging.NullHandler) for h in LOGGER.handlers)


@pytest.mark.parametrize("cls", ALL_CLASSES)
def test_invalid_verbose(cls):
    with pytest.raises(ValueError):
        cls(verbose=-1)
    with pytest.raises(TypeError):
        cls(verbose="yes")


def _relaxgen_records(caplog):
    return [r for r in caplog.records if r.name.startswith("relaxgen")]


def test_verbose_logs_every_generation(caplog):
    caplog.set_level(logging.INFO, logger="relaxgen")
    G = 4
    DifferentialEvolution(population_size=5, generations=G, seed=0, verbose=1).minimize(sphere, [(-1, 1)])
    records = _relaxgen_records(caplog)
    # start + one per generation (k=0 optional) + end
    assert G + 2 <= len(records) <= G + 3
    assert all(r.levelno == logging.INFO for r in records)


def test_verbose_interval(caplog):
    caplog.set_level(logging.INFO, logger="relaxgen")
    opt_kw = dict(population_size=5, generations=25, seed=0)
    DifferentialEvolution(verbose=True, **opt_kw).minimize(sphere, [(-1, 1)])
    n_default = len(_relaxgen_records(caplog))
    caplog.clear()
    DifferentialEvolution(verbose=5, **opt_kw).minimize(sphere, [(-1, 1)])
    n_five = len(_relaxgen_records(caplog))
    # True -> k in {10, 20, 25} (+0); 5 -> k in {5, 10, 15, 20, 25} (+0); plus start and end
    assert 5 <= n_default <= 6
    assert 7 <= n_five <= 8


def test_symbolic_regressor_verbose(caplog):
    caplog.set_level(logging.INFO, logger="relaxgen")
    x = np.linspace(-1, 1, 10)
    SymbolicRegressor(population_size=10, generations=3, seed=0, verbose=1).fit(x, x)
    assert len(_relaxgen_records(caplog)) >= 4


def test_verbose_does_not_print_to_stdout(capsys):
    DifferentialEvolution(population_size=5, generations=2, seed=0, verbose=True).minimize(sphere, [(-1, 1)])
    assert capsys.readouterr().out == ""


@contextlib.contextmanager
def bare_logging():
    """Temporarily remove every handler (including pytest's, which are re-added per test phase)."""
    root = logging.getLogger()
    saved_root, saved_handlers, saved_level = root.handlers[:], LOGGER.handlers[:], LOGGER.level
    root.handlers = []
    LOGGER.handlers = [logging.NullHandler()]
    LOGGER.setLevel(logging.WARNING)
    try:
        yield
    finally:
        root.handlers = saved_root
        LOGGER.handlers = saved_handlers
        LOGGER.setLevel(saved_level)


def _stream_handlers():
    return [h for h in LOGGER.handlers if isinstance(h, logging.StreamHandler)]


def test_setup_verbose_adds_single_stream_handler():
    with bare_logging():
        setup_verbose()
        setup_verbose()
        handlers = _stream_handlers()
        level = LOGGER.getEffectiveLevel()
    assert len(handlers) == 1
    assert handlers[0].stream is sys.stderr
    assert handlers[0].formatter._fmt == "[relaxgen] %(message)s"
    assert level <= logging.INFO


def test_setup_verbose_respects_existing_root_handler():
    with bare_logging():
        logging.getLogger().addHandler(logging.NullHandler())
        setup_verbose()
        handlers = _stream_handlers()
    assert handlers == []


def test_verbose_run_writes_to_stderr(capsys):
    with bare_logging():
        DifferentialEvolution(population_size=5, generations=2, seed=0, verbose=True).minimize(sphere, [(-1, 1)])
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "[relaxgen]" in captured.err
