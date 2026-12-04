"""Tests for the build methods of the agents."""

import geopandas as gpd
import numpy as np
from shapely.geometry import LineString, box

from geb.build.modules.agents import get_flopros_standards


def test_get_flopros_standards_takes_highest_region() -> None:
    """A reach that crosses several FLOPROS regions gets the highest standard, rounded."""
    flopros = gpd.GeoDataFrame(
        {"flood_protection_standard": [10.4, 100.0, np.nan]},
        geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1), box(2, 0, 3, 1)],
        crs="EPSG:4326",
    )
    reaches = gpd.GeoDataFrame(
        geometry=[
            box(0.1, 0.1, 0.4, 0.4),  # only the first region
            LineString([(0.5, 0.5), (1.5, 0.5)]),  # a river line across two regions
            box(2.2, 0.2, 2.8, 0.8),  # only the region without a standard
        ],
        index=[11, 12, 13],
        crs="EPSG:4326",
    )

    standards = get_flopros_standards(reaches, flopros)

    assert standards.index.name == "COMID"
    assert standards.loc[11, "flopros_standard"] == 10.0
    assert standards.loc[12, "flopros_standard"] == 100.0
    assert np.isnan(standards.loc[13, "flopros_standard"])
