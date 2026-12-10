"""Tests for the land surface build helpers."""

import numpy as np

from geb.build.modules.landsurface import (
    LAND_ELEVATION_PERCENTILES,
    get_cell_elevation_percentiles_m,
)


def test_cell_elevation_percentiles() -> None:
    """Each grid cell gets the percentiles of its own subgrid pixels; NaN without land."""
    # two grid cells of 2 x 2 subgrid pixels: 10-16 m, and one without land
    subgrid = np.array(
        [[10.0, 12.0, np.nan, np.nan], [14.0, 16.0, np.nan, np.nan]],
        dtype=np.float32,
    )
    percentiles = get_cell_elevation_percentiles_m(subgrid, subgrid_factor=2)
    assert percentiles.shape == (len(LAND_ELEVATION_PERCENTILES), 1, 2)
    np.testing.assert_allclose(percentiles[[0, 5, 10], 0, 0], [10.0, 13.0, 16.0])
    assert np.isnan(percentiles[:, 0, 1]).all()
