"""Tests for assigning FLOPROS flood protection standards to river subbasins."""

import logging

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import LineString, box

from geb.build.workflows.flood_protection import (
    get_flopros_standard_per_subbasin,
    get_reach_geometries,
)

LOGGER: logging.Logger = logging.getLogger("test_flood_protection")


def _flopros() -> gpd.GeoDataFrame:
    """Two adjacent FLOPROS polygons near the equator and one without a standard.

    Returns:
        FLOPROS polygons in EPSG:4326.
    """
    return gpd.GeoDataFrame(
        {"flood_protection_standard": [100.0, 30.4, float("nan")]},
        geometry=[box(0.0, 0.0, 1.0, 1.0), box(1.0, 0.0, 2.0, 1.0), box(5, 5, 6, 6)],
        crs="EPSG:4326",
    )


def _subbasins(geometries: list) -> gpd.GeoDataFrame:
    """Subbasins indexed by COMID.

    Args:
        geometries: Subbasin geometries in EPSG:4326.

    Returns:
        Subbasins with COMIDs 1, 2, ...
    """
    return gpd.GeoDataFrame(
        geometry=geometries,
        index=pd.Index(range(1, len(geometries) + 1), name="COMID"),
        crs="EPSG:4326",
    )


def test_intersecting_and_nearby_coastal_subbasins() -> None:
    """Intersecting subbasins take the highest standard; a nearby one takes the nearest."""
    subbasins: gpd.GeoDataFrame = _subbasins(
        [
            box(0.2, 0.2, 0.4, 0.4),  # inside the 100-year polygon
            box(0.9, 0.2, 1.1, 0.4),  # straddles both polygons
            box(2.02, 0.2, 2.04, 0.4),  # about 2 km east of the 30-year polygon
        ]
    )
    standards: pd.DataFrame = get_flopros_standard_per_subbasin(
        subbasins, _flopros(), logger=LOGGER
    )
    assert standards["flopros_standard"].to_dict() == {1: 100.0, 2: 100.0, 3: 30.0}


def test_subbasin_too_far_from_flopros_raises() -> None:
    """A subbasin far from any polygon with a standard has no FLOPROS data."""
    # Inside the polygon without a standard, hundreds of km from the others.
    subbasins: gpd.GeoDataFrame = _subbasins(
        [box(0.2, 0.2, 0.4, 0.4), box(5.2, 5.2, 5.4, 5.4)]
    )
    with pytest.raises(ValueError, match="FLOPROS data is unavailable"):
        get_flopros_standard_per_subbasin(subbasins, _flopros(), logger=LOGGER)


def test_negative_maximum_gap_raises() -> None:
    """A negative maximum gap is invalid."""
    with pytest.raises(ValueError, match="non-negative"):
        get_flopros_standard_per_subbasin(
            _subbasins([box(0.2, 0.2, 0.4, 0.4)]),
            _flopros(),
            logger=LOGGER,
            maximum_gap_m=-1.0,
        )


def test_gap_is_measured_in_meters() -> None:
    """A subbasin about 15 km from the nearest polygon needs a maximum gap above 15 km."""
    # 0.135 degrees east of the 30-year polygon at the equator is about 15 km.
    subbasins: gpd.GeoDataFrame = _subbasins([box(2.135, 0.2, 2.2, 0.4)])
    with pytest.raises(ValueError, match="more than 10000 m"):
        get_flopros_standard_per_subbasin(subbasins, _flopros(), logger=LOGGER)
    standards: pd.DataFrame = get_flopros_standard_per_subbasin(
        subbasins, _flopros(), logger=LOGGER, maximum_gap_m=20_000.0
    )
    assert standards["flopros_standard"].to_dict() == {1: 30.0}


def test_reach_without_subbasin_uses_its_river_line() -> None:
    """A river reach without a subbasin polygon gets a standard from its river line."""
    subbasins: gpd.GeoDataFrame = _subbasins([box(0.2, 0.2, 0.4, 0.4)])
    rivers: gpd.GeoDataFrame = gpd.GeoDataFrame(
        geometry=[
            LineString([(0.3, 0.3), (0.3, 0.2)]),
            # Coastal outlet reach without a subbasin, about 2 km east of the
            # 30-year polygon.
            LineString([(2.02, 0.5), (2.04, 0.5)]),
        ],
        index=pd.Index([1, 2], name="COMID"),
        crs="EPSG:4326",
    )
    reach_geometries: gpd.GeoDataFrame = get_reach_geometries(subbasins, rivers)
    assert list(reach_geometries.index) == [1, 2]
    # The subbasin polygon is kept where it exists.
    assert reach_geometries.geometry.loc[1].equals(subbasins.geometry.loc[1])
    standards: pd.DataFrame = get_flopros_standard_per_subbasin(
        reach_geometries, _flopros(), logger=LOGGER
    )
    assert standards["flopros_standard"].to_dict() == {1: 100.0, 2: 30.0}


def test_reach_geometries_without_missing_reaches() -> None:
    """With a subbasin for every reach, the subbasin polygons are returned unchanged."""
    subbasins: gpd.GeoDataFrame = _subbasins(
        [box(0.2, 0.2, 0.4, 0.4), box(1.2, 0.2, 1.4, 0.4)]
    )
    rivers: gpd.GeoDataFrame = gpd.GeoDataFrame(
        geometry=[LineString([(0.3, 0.3), (0.3, 0.2)])] * 2,
        index=pd.Index([2, 1], name="COMID"),
        crs="EPSG:4326",
    )
    reach_geometries: gpd.GeoDataFrame = get_reach_geometries(subbasins, rivers)
    assert list(reach_geometries.index) == [2, 1]
    assert reach_geometries.geom_type.eq("Polygon").all()
