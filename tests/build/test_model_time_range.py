"""Tests for the conversion of the build model time range to datetimes."""

import warnings
from datetime import date, datetime

import pandas as pd
import pytest
import xarray as xr

from geb.build import GEBModel


@pytest.mark.parametrize(
    "value",
    [date(2000, 1, 2), datetime(2000, 1, 2)],
)
def test_as_datetime_returns_midnight_datetime(value: date | datetime) -> None:
    """Dates and datetimes are both converted to a datetime at midnight.

    Args:
        value: The stored model time range value.
    """
    converted: datetime = GEBModel._as_datetime(value)
    assert type(converted) is datetime
    assert converted == datetime(2000, 1, 2)


def test_as_datetime_keeps_time_of_datetime() -> None:
    """A datetime that already has a time is returned unchanged."""
    value: datetime = datetime(2000, 1, 2, 6, 30)
    assert GEBModel._as_datetime(value) == value


def test_as_datetime_rejects_invalid_type() -> None:
    """Values that are not a date or datetime raise a TypeError."""
    with pytest.raises(TypeError):
        GEBModel._as_datetime("2000-01-02")  # ty:ignore[invalid-argument-type]


def test_as_datetime_slicing_does_not_warn() -> None:
    """Slicing a time index with the converted values raises no pandas warning."""
    data_array: xr.DataArray = xr.DataArray(
        range(48),
        coords={"time": pd.date_range("2000-01-01", periods=48, freq="h")},
        dims="time",
    )
    start: datetime = GEBModel._as_datetime(date(2000, 1, 1))
    end: datetime = GEBModel._as_datetime(date(2000, 1, 2))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        selected: xr.DataArray = data_array.sel(time=slice(start, end))
    assert selected.time.size == 25
