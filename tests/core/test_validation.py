import numpy as np
import pytest

from relaxgen.core import check_choice, check_float, check_int, check_verbose


def test_check_int_valid():
    assert check_int("n", 5) == 5
    assert isinstance(check_int("n", np.int64(5)), int)
    assert check_int("n", 2, min_value=2, max_value=2) == 2


@pytest.mark.parametrize("value", [True, 10.0, "3", None, np.float64(2.0)])
def test_check_int_type_error(value):
    with pytest.raises(TypeError, match="my_param"):
        check_int("my_param", value)


@pytest.mark.parametrize("value, kw", [(1, {"min_value": 2}), (11, {"max_value": 10}), (-1, {"min_value": 0})])
def test_check_int_value_error(value, kw):
    with pytest.raises(ValueError, match="my_param"):
        check_int("my_param", value, **kw)


def test_check_float_valid():
    assert check_float("r", 1) == 1.0
    assert isinstance(check_float("r", 1), float)
    assert check_float("r", np.float32(0.5)) == 0.5
    assert check_float("r", 0.0, low=0.0, high=1.0) == 0.0
    assert check_float("r", 1.0, low=0.0, high=1.0) == 1.0


@pytest.mark.parametrize("value", [True, "0.5", None, [0.5], 1 + 1j])
def test_check_float_type_error(value):
    with pytest.raises(TypeError, match="rate"):
        check_float("rate", value)


@pytest.mark.parametrize(
    "value, kw",
    [
        (np.nan, {}),
        (-0.1, {"low": 0.0}),
        (1.1, {"high": 1.0}),
        (0.0, {"low": 0.0, "low_inclusive": False}),
        (1.0, {"high": 1.0, "high_inclusive": False}),
    ],
)
def test_check_float_value_error(value, kw):
    with pytest.raises(ValueError, match="rate"):
        check_float("rate", value, **kw)


def test_check_choice():
    assert check_choice("selection", "ranking", ["tournament", "ranking"]) == "ranking"
    with pytest.raises(ValueError, match="selection") as info:
        check_choice("selection", "bogus", ["tournament", "ranking"])
    assert "tournament" in str(info.value) and "ranking" in str(info.value)
    with pytest.raises(TypeError, match="selection"):
        check_choice("selection", 1, ["tournament", "ranking"])


@pytest.mark.parametrize("value, expected", [(False, 0), (0, 0), (True, 10), (1, 1), (5, 5), (np.int64(3), 3)])
def test_check_verbose_valid(value, expected):
    assert check_verbose(value) == expected


def test_check_verbose_errors():
    with pytest.raises(ValueError):
        check_verbose(-1)
    for bad in ("yes", 1.5, None):
        with pytest.raises(TypeError):
            check_verbose(bad)
