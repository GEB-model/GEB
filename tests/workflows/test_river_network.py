"""Tests for the river network workflows."""

import numpy as np
import pyflwdir
import pytest
from pyflwdir.dem import fill_depressions
from rasterio.transform import from_origin

from geb.workflows.river_network import HAND_NODATA, height_above_nearest_drain


def make_flow_raster(
    elevation_m: np.ndarray, nodata: float = -9999.0
) -> pyflwdir.FlwdirRaster:
    """Builds a D8 flow raster from the depression-filled elevation.

    Args:
        elevation_m: Elevation, with nodata outside the domain (m).
        nodata: Value of cells outside the domain.

    Returns:
        The flow raster.
    """
    _, flow_directions = fill_depressions(elevation_m, nodata=nodata)
    return pyflwdir.from_array(
        flow_directions,
        ftype="d8",
        transform=from_origin(5.0, 50.0, 1 / 1200, 1 / 1200),
        latlon=True,
    )


def test_height_above_nearest_drain_matches_pyflwdir() -> None:
    """The compiled HAND gives exactly the result of pyflwdir's own implementation."""
    rng: np.random.Generator = np.random.default_rng(42)
    size: int = 120
    rows, cols = np.mgrid[0:size, 0:size]
    elevation_m: np.ndarray = (
        rng.random((size, size)) * 5.0 + (rows + cols) * 0.5
    ).astype(np.float32)
    elevation_m[:10, :15] = -9999.0  # outside the domain
    flow_raster: pyflwdir.FlwdirRaster = make_flow_raster(elevation_m)
    is_drain: np.ndarray = flow_raster.upstream_area("cell") > 50

    expected: np.ndarray = flow_raster.hand(is_drain, elevation_m)
    result: np.ndarray = height_above_nearest_drain(flow_raster, is_drain, elevation_m)

    assert result.shape == elevation_m.shape
    assert result.dtype == np.float64
    np.testing.assert_array_equal(result, expected)
    assert (result[:10, :15] == HAND_NODATA).all()
    assert (result[is_drain] == 0.0).all()


def test_height_above_nearest_drain_without_drains_is_relative_to_pit() -> None:
    """Without drains, every cell's height is relative to the pit it drains to."""
    # a single slope towards column 0, which forms the outlet edge
    elevation_m: np.ndarray = np.tile(np.arange(6, dtype=np.float32) * 2.0, (4, 1))
    flow_raster: pyflwdir.FlwdirRaster = make_flow_raster(elevation_m)
    is_drain: np.ndarray = np.zeros(elevation_m.shape, dtype=bool)

    result: np.ndarray = height_above_nearest_drain(flow_raster, is_drain, elevation_m)

    np.testing.assert_array_equal(result, flow_raster.hand(is_drain, elevation_m))
    assert (result >= 0.0).all()


def test_height_above_nearest_drain_rejects_wrong_shape() -> None:
    """Inputs that do not have the shape of the flow raster raise a ValueError."""
    elevation_m: np.ndarray = np.tile(np.arange(6, dtype=np.float32), (4, 1))
    flow_raster: pyflwdir.FlwdirRaster = make_flow_raster(elevation_m)

    with pytest.raises(ValueError, match="drain"):
        height_above_nearest_drain(
            flow_raster, np.zeros((3, 6), dtype=bool), elevation_m
        )
    with pytest.raises(ValueError, match="elevation"):
        height_above_nearest_drain(
            flow_raster, np.zeros((4, 6), dtype=bool), elevation_m[:, :5]
        )
