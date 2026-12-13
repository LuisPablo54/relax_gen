from pathlib import Path

import numpy as np
import pytest

TESTS_DIR = Path(__file__).parent


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: slow tests (e.g. building a wheel); deselect with -m 'not slow'")


@pytest.fixture
def data_csv_path():
    return TESTS_DIR / "data.csv"


@pytest.fixture
def poly_data(data_csv_path):
    """(x, y) of the degree-5 polynomial in data.csv (true coefficients [1, 1, -14, 3, -4, 1])."""
    data = np.loadtxt(data_csv_path, delimiter=",", skiprows=1)
    return data[:, 0], data[:, 1]


@pytest.fixture
def repo_root():
    return TESTS_DIR.parent
